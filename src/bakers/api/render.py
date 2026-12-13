"""Tool results → what the UI shows (SPEC §7, §9). Code renders every number; the LLM never
retypes one.

- `sources`: one card per `search_docs` hit, or one source line per kitchen, sales or secret
  result. The secret's line has no text and is marked `restricted`.
- `artifact`: a sales result as a Markdown table, plus its charts with their rows filled in
  (the tool names the rows by key; the UI gets the data itself).
"""

from typing import Any, Literal

from pydantic import BaseModel

SALES_TOOLS = {"get_sales", "get_ratings", "sales_report"}
KITCHEN_TOOLS = {"get_recipe", "scale_recipe", "convert_units", "find_by_allergen"}

# Status text per tool call (SSE `status`). Delegates are "asking the <agent> agent…".
STATUS = {
    "search_docs": "searching documents…",
    "get_sales": "querying sales…",
    "get_ratings": "reading ratings…",
    "sales_report": "building the sales report…",
    "get_recipe": "reading the recipe…",
    "scale_recipe": "scaling the recipe…",
    "convert_units": "converting units…",
    "find_by_allergen": "checking allergens…",
    "get_secret_recipe": "opening the restricted recipe…",
}


def status(tool: str) -> str:
    if tool.startswith("ask_"):
        return f"asking the {tool.removeprefix('ask_')} agent…"
    return STATUS.get(tool, f"running {tool}…")


class Source(BaseModel):
    kind: Literal["docs", "sales", "kitchen", "secret"]
    title: str
    doc_id: str | None = None
    section: str | None = None
    collection: str | None = None
    score: float | None = None
    text: str | None = None
    restricted: bool = False


class Chart(BaseModel):
    chart: str
    x: str
    y: str
    data: list[dict[str, Any]]
    label: str | None = None
    x_cut: float | None = None
    y_cut: float | None = None


class Artifact(BaseModel):
    tool: str
    title: str
    table: str  # Markdown
    charts: list[Chart] = []


def sources(tool: str, result: dict[str, Any]) -> list[Source]:
    """The sources a successful tool result gives the answer."""
    if tool == "search_docs":
        return [
            Source(
                kind="docs",
                title=h.get("product") or h["doc_id"],
                doc_id=h["doc_id"],
                section=h.get("section"),
                collection=h.get("collection"),
                score=h.get("score"),
                text=h.get("text"),
            )
            for h in result.get("hits", [])
        ]
    if tool == "get_secret_recipe":
        title = result.get("product") or "Restricted recipe"
        return [Source(kind="secret", title=title, doc_id=result.get("doc_id"), restricted=True)]
    if tool in SALES_TOOLS:
        return [Source(kind="sales", title=f"Sales data ({_period(result)})")]
    if tool == "convert_units":
        return [Source(kind="kitchen", title=s) for s in result.get("sources", [])]
    if tool in {"get_recipe", "scale_recipe"}:
        return [Source(kind="kitchen", title=result["product"], doc_id=result["doc_id"])]
    if tool == "find_by_allergen":
        return [Source(kind="kitchen", title="Recipe allergen data")]
    return []


def artifact(tool: str, result: dict[str, Any]) -> Artifact | None:
    """A sales result as a table and its charts; None for any other tool."""
    if tool not in SALES_TOOLS:
        return None
    charts = [
        Chart(**{k: v for k, v in c.items() if k != "rows"}, data=result.get(c["rows"]) or [])
        for c in result.get("artifact", [])
    ]
    title = {"get_sales": "Sales", "get_ratings": "Ratings", "sales_report": "Sales report"}[tool]
    if product := result.get("product"):
        title += f": {product}"
    return Artifact(
        tool=tool, title=f"{title}, {_period(result)}", table=_table(tool, result), charts=charts
    )


# ---- tables --------------------------------------------------------------------------

SALES_COLS = {"revenue": "Revenue", "units": "Units", "orders": "Orders", "aov": "AOV"}
RATING_COLS = {
    "avg_rating": "Avg rating",
    "reviews": "Reviews",
    "positive_pct": "% positive",
    "negative_pct": "% negative",
}
REPORT_COLS = {
    "product": "Product",
    "revenue": "Revenue",
    "units": "Units",
    "share_pct": "Share",
    "avg_rating": "Rating",
    "quadrant": "Quadrant",
    "revenue_change_pct": "Revenue change",
}
MONEY = {"revenue", "aov"}
TEXT_COLS = {"key", "product", "quadrant"}


def _period(result: dict[str, Any]) -> str:
    p = result.get("period") or {}
    out = str(p.get("label", "?"))
    if p.get("start"):
        out += f": {p['start']} → {p['end']}"
    return out + (" (partial)" if p.get("partial") else "")


def _fmt(key: str, v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool) or not isinstance(v, int | float):
        return str(v)
    if key in MONEY:
        return f"{v:,.2f}"
    if key.endswith("_pct"):
        sign = "+" if key.endswith("change_pct") and v > 0 else ""
        return f"{sign}{v:.1f}%"
    return f"{v:,}" if isinstance(v, int) else f"{v:,.2f}"


def _md(cols: dict[str, str], rows: list[dict[str, Any]]) -> str:
    head = "| " + " | ".join(cols.values()) + " |"
    rule = "|" + "|".join(" --- " if k in TEXT_COLS else " ---: " for k in cols) + "|"
    body = ["| " + " | ".join(_fmt(k, r.get(k)) for k in cols) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def _table(tool: str, r: dict[str, Any]) -> str:
    if tool == "sales_report":
        return (
            _md(REPORT_COLS, r.get("products", []))
            + "\n\n"
            + _md({"key": "", **SALES_COLS}, [{"key": "Total", **r["totals"]}])
        )
    cols = SALES_COLS if tool == "get_sales" else RATING_COLS
    parts = []
    if rows := r.get("rows"):
        extra = {"share_pct": "Share"} if tool == "get_sales" else {}
        if any(row.get("revenue_change_pct") is not None for row in rows):
            extra["revenue_change_pct"] = "Revenue change"
        group = str(r.get("group_by", "")).replace("_", " ").capitalize()
        parts.append(_md({"key": group, **cols, **extra}, [*rows, {"key": "Total", **r["totals"]}]))
    else:
        parts.append(_md({"key": "", **cols}, [{"key": "Total", **r["totals"]}]))
    if (c := r.get("compare")) and c.get("now"):
        pair = [
            {"key": f"{side['label']} ({side['start']} → {side['end']})", **side["totals"]}
            for side in (c["now"], c["before"])
        ]
        change_row = {"key": "Change"} | {
            k: _fmt("change_pct", v) for k, v in (c.get("change_pct") or {}).items()
        }
        parts.append(_md({"key": "Like for like", **cols}, [*pair, change_row]))
    if r.get("unknown_pct") is not None:
        parts.append(
            f"{r['unknown_pct']:.1f}% of orders have no {r['group_by'].replace('_', ' ')}."
        )
    return "\n\n".join(parts)
