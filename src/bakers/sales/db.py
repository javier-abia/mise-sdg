"""DuckDB in memory over the original CSVs (SPEC §7). Code computes every number.

Two views, typed explicitly so a malformed CSV fails at startup, not mid-answer:
- `sales`: one row per order (order_id is unique), `amount = price x quantity`.
- `reviews`: rating plus the product and price the review text names. The text is
  generated from a template, so a regex over the 7 product names finds exactly one;
  reviews with no text have no product and only count in unfiltered totals.

Every tool returns JSON with the period it used. `artifact` is a list of charts over rows
already in the result, so the API can draw them without the LLM retyping numbers.
"""

import statistics
from datetime import date
from pathlib import Path
from typing import Any, Literal

import duckdb

from bakers.mcp.docs import resolve_product
from bakers.sales.period import Compare, Period, comparison, parse_period

SalesGroup = Literal["month", "product", "time_of_sale", "payment"]
RatingsGroup = Literal["month", "product"]
GOOD_RATING = 4.0

_SALES_COLUMNS = {
    "date": "DATE",
    "order_id": "BIGINT",
    "item_name": "VARCHAR",
    "item_price": "DECIMAL(8,2)",
    "quantity": "INTEGER",
    "transaction_type": "VARCHAR",
    "time_of_sale": "VARCHAR",
    "transaction_amount": "DECIMAL(10,2)",
}
_REVIEW_COLUMNS = {
    "date": "DATE",
    "rating": "TINYINT",
    "review_title": "VARCHAR",
    "review_content": "VARCHAR",
}
# Grouping column per `group_by`. Nullable ones are reported with a "% unknown" figure.
_GROUP_SQL = {
    "month": "strftime(date, '%Y-%m')",
    "product": "product",
    "time_of_sale": "time_of_sale",
    "payment": "payment",
}
_NULLABLE = {"time_of_sale", "payment"}


def _read_csv(path: Path, columns: dict[str, str]) -> str:
    cols = ", ".join(f"'{k}': '{v}'" for k, v in columns.items())
    return f"read_csv('{path}', header = true, columns = {{{cols}}}, dateformat = '%Y-%m-%d')"


def _pct(part: float, whole: float) -> float | None:
    return round(100 * part / whole, 1) if whole else None


def _change(now: float | None, before: float | None) -> float | None:
    return round(100 * (now - before) / before, 1) if now is not None and before else None


class SalesDB:
    def __init__(self, datasets_dir: Path, now: date) -> None:
        self.now = now
        self.con = duckdb.connect(":memory:")
        sales = _read_csv(datasets_dir / "bakery_sales_data.csv", _SALES_COLUMNS)
        self.con.execute(f"""
            CREATE TABLE sales AS SELECT
                date, order_id, item_name AS product, item_price::DOUBLE AS price, quantity,
                transaction_type AS payment, time_of_sale,
                transaction_amount::DOUBLE AS amount
            FROM {sales}""")
        self.products: list[str] = [
            r[0]
            for r in self.con.execute("SELECT DISTINCT product FROM sales ORDER BY 1").fetchall()
        ]
        names = "|".join(self.products)  # plain words; no regex metacharacters
        reviews = _read_csv(datasets_dir / "bakery_reviews_data.csv", _REVIEW_COLUMNS)
        self.con.execute(f"""
            CREATE TABLE reviews AS SELECT
                date, rating, review_title AS title, review_content AS text,
                nullif(regexp_extract(review_content, '({names})', 1), '') AS product,
                TRY_CAST(nullif(regexp_extract(review_content, '(\\d+\\.\\d{{2}})€', 1), '')
                         AS DOUBLE) AS price
            FROM {reviews}""")
        first = self.con.execute("SELECT min(date) FROM sales").fetchone()
        assert first and first[0], "sales CSV is empty"
        self.first: date = first[0]

    # ---- helpers ----------------------------------------------------------------------

    def period(self, text: str) -> Period:
        return parse_period(text, self.now, self.first)

    def product(self, name: str | None) -> str | None:
        return resolve_product(name, self.products) if name else None

    def _rows(self, sql: str, params: list[Any]) -> list[dict[str, Any]]:
        # FastMCP runs sync tools in a thread pool; a connection is not safe across
        # threads, so each query gets its own cursor over the shared in-memory database.
        with self.con.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description or []]
            return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def _sales(
        self, p: Period, product: str | None, group: str | None
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        where = "date BETWEEN ? AND ?" + (" AND product = ?" if product else "")
        params: list[Any] = [p.start, p.end, *([product] if product else [])]
        agg = """round(coalesce(sum(amount), 0), 2) AS revenue,
                 coalesce(sum(quantity), 0)::INTEGER AS units, count(*) AS orders,
                 round(sum(amount) / nullif(count(*), 0), 2) AS aov"""
        totals = self._rows(f"SELECT {agg} FROM sales WHERE {where}", params)[0]
        if not group:
            return totals, []
        key = _GROUP_SQL[group]
        rows = self._rows(
            f"SELECT coalesce({key}, 'unknown') AS key, {agg} FROM sales WHERE {where} "
            "GROUP BY 1 ORDER BY 1",
            params,
        )
        for r in rows:
            r["share_pct"] = _pct(r["revenue"], totals["revenue"])
        return totals, rows

    def _ratings(
        self, p: Period, product: str | None, group: str | None
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        where = "date BETWEEN ? AND ?" + (" AND product = ?" if product else "")
        params: list[Any] = [p.start, p.end, *([product] if product else [])]
        agg = """round(avg(rating), 2) AS avg_rating, count(*) AS reviews,
                 round(100 * avg((rating >= 4)::INT), 1) AS positive_pct,
                 round(100 * avg((rating <= 2)::INT), 1) AS negative_pct"""
        totals = self._rows(f"SELECT {agg} FROM reviews WHERE {where}", params)[0]
        if not group:
            return totals, []
        key = _GROUP_SQL[group]
        rows = self._rows(
            f"SELECT {key} AS key, {agg} FROM reviews WHERE {where} AND {key} IS NOT NULL "
            "GROUP BY 1 ORDER BY 1",
            params,
        )
        return totals, rows

    # ---- tools ------------------------------------------------------------------------

    def get_sales(
        self,
        period: str,
        product: str | None = None,
        group_by: SalesGroup | None = None,
        compare: Compare | None = None,
    ) -> dict[str, Any]:
        p, prod = self.period(period), self.product(product)
        totals, rows = self._sales(p, prod, group_by)
        out: dict[str, Any] = {"period": p.as_dict(), "product": prod, "totals": totals}
        if group_by:
            out |= {"group_by": group_by, "rows": rows}
            if group_by in _NULLABLE:
                unknown = sum(r["orders"] for r in rows if r["key"] == "unknown")
                out["unknown_pct"] = _pct(unknown, totals["orders"])
            out["artifact"] = [{"chart": "bar", "x": "key", "y": "revenue", "rows": "rows"}]
        if compare:
            out["compare"] = self._compare(p, compare, prod, group_by, rows)
        return out

    def _compare(
        self,
        p: Period,
        kind: Compare,
        product: str | None,
        group_by: str | None,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """The like-for-like pair. It can cover fewer days than `p` (trimmed to the data),
        so it carries its own totals and `p`'s headline totals stay as asked."""
        out: dict[str, Any] = {"type": kind, "now": None, "before": None, "change_pct": None}
        for r in rows:
            r["revenue_change_pct"] = None
        pair = comparison(p, kind, self.first)
        if pair is None:
            return out | {"note": "no data for the earlier period"}
        (now, now_rows), (before, before_rows) = (self._sales(x, product, group_by) for x in pair)
        metrics = ("revenue", "units", "orders", "aov")
        out |= {
            "now": pair[0].as_dict() | {"totals": now},
            "before": pair[1].as_dict() | {"totals": before},
            "change_pct": {m: _change(now[m], before[m]) for m in metrics},
            "note": None,
        }
        if group_by and group_by != "month":  # months never line up across windows
            a = {r["key"]: r["revenue"] for r in now_rows}
            b = {r["key"]: r["revenue"] for r in before_rows}
            for r in rows:
                r["revenue_change_pct"] = _change(a.get(r["key"]), b.get(r["key"]))
        return out

    def get_ratings(
        self, period: str, product: str | None = None, group_by: RatingsGroup | None = None
    ) -> dict[str, Any]:
        p, prod = self.period(period), self.product(product)
        totals, rows = self._ratings(p, prod, group_by)
        out: dict[str, Any] = {"period": p.as_dict(), "product": prod, "totals": totals}
        if group_by:
            out |= {"group_by": group_by, "rows": rows}
            out["artifact"] = [{"chart": "bar", "x": "key", "y": "avg_rating", "rows": "rows"}]
        return out

    def sales_report(self, period: str) -> dict[str, Any]:
        p = self.period(period)
        pair = comparison(p, "previous", self.first) if p.unit != "all" else None
        totals, by_product = self._sales(p, None, "product")
        change: dict[str, float | None] = {}
        if pair:  # like-for-like; may be trimmed to fewer days than the KPI window
            now = {r["key"]: r["revenue"] for r in self._sales(pair[0], None, "product")[1]}
            before = {r["key"]: r["revenue"] for r in self._sales(pair[1], None, "product")[1]}
            change = {x: _change(now.get(x), before.get(x)) for x in self.products}
        ratings = {r["key"]: r for r in self._ratings(p, None, "product")[1]}

        revenues = {r["key"]: r["revenue"] for r in by_product}
        median = statistics.median([revenues.get(x, 0.0) for x in self.products])
        products = []
        for name in self.products:
            row = next((r for r in by_product if r["key"] == name), None) or {
                "revenue": 0.0,
                "units": 0,
                "orders": 0,
                "aov": None,
                "share_pct": 0.0,
            }
            rating = ratings.get(name, {})
            avg = rating.get("avg_rating")
            good, high = avg is not None and avg >= GOOD_RATING, row["revenue"] > median
            products.append(
                {
                    "product": name,
                    **{k: v for k, v in row.items() if k != "key"},
                    "avg_rating": avg,
                    "reviews": rating.get("reviews", 0),
                    "quadrant": None
                    if avg is None
                    else {
                        (True, True): "star",
                        (False, True): "fix",
                        (True, False): "keep",
                        (False, False): "review",
                    }[(good, high)],
                    "revenue_change_pct": change.get(name),
                }
            )
        movers = sorted((c, x) for x, c in change.items() if c is not None)
        monthly = self._sales(p, None, "month")[1]
        return {
            "period": p.as_dict(),
            "compared": {"now": pair[0].as_dict(), "before": pair[1].as_dict()} if pair else None,
            "totals": totals,
            "products": products,
            "quadrant_rule": {"good_rating": GOOD_RATING, "revenue_median": round(median, 2)},
            "up": [x for c, x in reversed(movers) if c > 0],
            "down": [x for c, x in movers if c < 0],
            "price_history": self._price_history(p),
            "monthly": [{"month": r["key"], "revenue": r["revenue"]} for r in monthly],
            "artifact": [
                {"chart": "line", "x": "month", "y": "revenue", "rows": "monthly"},
                {
                    "chart": "quadrant",
                    "x": "revenue",
                    "y": "avg_rating",
                    "label": "product",
                    "rows": "products",
                    "x_cut": round(median, 2),
                    "y_cut": GOOD_RATING,
                },
            ],
        }

    def _price_history(self, p: Period) -> dict[str, list[dict[str, Any]]]:
        """Every price each product had up to the period end, with the dates it was first
        and last charged, so a rise inside or just before the period shows."""
        rows = self._rows(
            """SELECT product, price, min(date) AS first, max(date) AS last FROM sales
               WHERE date <= ? GROUP BY ALL ORDER BY product, first""",
            [p.end],
        )
        out: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(r["product"], []).append(
                {"price": r["price"], "from": r["first"].isoformat(), "to": r["last"].isoformat()}
            )
        return out
