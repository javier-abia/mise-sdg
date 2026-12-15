"""Sales tools (SPEC §7): period parsing, like-for-like comparisons and the KPIs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pytest
from fastmcp.exceptions import ToolError

from bakers.core.config import Settings
from bakers.sales.db import SalesDB
from bakers.sales.period import Compare, comparison, parse_period

pytestmark = pytest.mark.unit
REPO = Path(__file__).parent.parent
DATASET = REPO / Settings(_env_file=None).dataset_dir / "Datasets"
needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="dataset is git-ignored")
NOW, FIRST = date(2025, 6, 13), date(2022, 4, 1)

SALES_HEADER = (
    "date,order_id,item_name,item_price,quantity,transaction_type,time_of_sale,transaction_amount"
)
REVIEWS_HEADER = "date,rating,review_title,review_content"


def write_tiny(d: Path) -> Path:
    """Two products, two years, a null payment and a review with no text."""
    sales = [
        "2024-03-01,0,Brownie,6.5,2,Cash,Morning,13.0",
        "2024-06-20,1,Lemonade,1.5,4,,Evening,6.0",  # after Jun 13: outside YoY window
        "2025-03-01,2,Brownie,7.0,3,Credit Card,,21.0",
        "2025-06-13,3,Lemonade,1.75,2,Cash,Morning,3.5",
    ]
    reviews = [
        '2025-01-05,1,Bad,"The Lemonade was awful, 1.75€ wasted."',
        '2025-02-05,2,Meh,"Lemonade again. Not worth 1.75€."',
        '2025-02-06,5,Great,"Loved the Brownie, 7.00€ well spent."',
        "2025-02-07,4,Nice,",
    ]
    d.mkdir(parents=True, exist_ok=True)
    (d / "bakery_sales_data.csv").write_text("\n".join([SALES_HEADER, *sales]) + "\n")
    (d / "bakery_reviews_data.csv").write_text("\n".join([REVIEWS_HEADER, *reviews]) + "\n")
    return d


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> SalesDB:
    return SalesDB(write_tiny(tmp_path_factory.mktemp("ds")), NOW)


@pytest.fixture(scope="module")
def real() -> SalesDB:
    return SalesDB(DATASET, NOW)


# ---- period parser -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "start", "end", "partial"),
    [
        ("2024", date(2024, 1, 1), date(2024, 12, 31), False),
        ("2025", date(2025, 1, 1), NOW, True),
        ("ytd", date(2025, 1, 1), NOW, True),
        ("2022", FIRST, date(2022, 12, 31), True),
        ("2024-Q3", date(2024, 7, 1), date(2024, 9, 30), False),
        ("2024-q1", date(2024, 1, 1), date(2024, 3, 31), False),
        ("2024-02", date(2024, 2, 1), date(2024, 2, 29), False),
        ("2025-06", date(2025, 6, 1), NOW, True),
        ("last_month", date(2025, 5, 1), date(2025, 5, 31), False),
        ("all", FIRST, NOW, False),
    ],
)
def test_period_windows(text: str, start: date, end: date, partial: bool) -> None:
    p = parse_period(text, NOW, FIRST)
    assert (p.start, p.end, p.partial) == (start, end, partial)


@pytest.mark.parametrize("text", ["2024-13", "Q3", "yesterday", "2030", "2021", "0000", "9999-12"])
def test_bad_period_is_a_retryable_error(text: str) -> None:
    with pytest.raises(ToolError, match=r"period|no data"):
        parse_period(text, NOW, FIRST)


def test_yoy_2025_compares_jan1_to_jun13_in_both_years() -> None:
    pair = comparison(parse_period("2025", NOW, FIRST), "yoy", FIRST)
    assert pair
    now, before = pair
    assert (now.start, now.end) == (date(2025, 1, 1), date(2025, 6, 13))
    assert (before.start, before.end) == (date(2024, 1, 1), date(2024, 6, 13))
    assert before.partial


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("2025-06", date(2025, 5, 1), date(2025, 5, 13)),  # partial month: same days
        ("2024-03", date(2024, 2, 1), date(2024, 2, 29)),  # full month: full month before
        ("2024-Q1", date(2023, 10, 1), date(2023, 12, 31)),
    ],
)
def test_previous_is_like_for_like(text: str, start: date, end: date) -> None:
    pair = comparison(parse_period(text, NOW, FIRST), "previous", FIRST)
    assert pair
    assert (pair[1].start, pair[1].end) == (start, end)


@pytest.mark.parametrize(
    ("now", "text", "kind", "end"),
    [
        (date(2025, 3, 30), "2025-03", "previous", date(2025, 2, 28)),  # clamp, not Feb 27
        (date(2024, 2, 28), "2024-02", "yoy", date(2023, 2, 28)),
        (date(2025, 5, 30), "2025-05", "previous", date(2025, 4, 30)),
    ],
)
def test_partial_month_end_clamps_to_the_shorter_month(
    now: date, text: str, kind: Compare, end: date
) -> None:
    pair = comparison(parse_period(text, now, FIRST), kind, FIRST)
    assert pair
    assert pair[1].end == end


def test_comparison_before_the_data_trims_both_sides() -> None:
    pair = comparison(parse_period("2023", NOW, FIRST), "yoy", FIRST)
    assert pair
    now, before = pair
    assert (now.start, before.start) == (date(2023, 4, 1), FIRST)
    assert now.partial and before.partial
    assert comparison(parse_period("2022", NOW, FIRST), "yoy", FIRST) is None


# ---- tools on a tiny CSV -----------------------------------------------------------------


def test_sales_totals_and_product_match(tiny: SalesDB) -> None:
    out = tiny.get_sales("all", product="  brownie ")
    assert out["product"] == "Brownie"
    assert out["totals"] == {"revenue": 34.0, "units": 5, "orders": 2, "aov": 17.0}
    assert out["period"]["label"] == "all"


def test_plural_product_resolves_to_singular(tiny: SalesDB) -> None:
    assert tiny.get_sales("all", product="brownies")["product"] == "Brownie"


def test_unknown_product_lists_valid_ones(tiny: SalesDB) -> None:
    with pytest.raises(ToolError, match="Valid products: Brownie, Lemonade"):
        tiny.get_sales("all", product="Cheesecake")


def test_nullable_group_reports_unknown_share(tiny: SalesDB) -> None:
    out = tiny.get_sales("all", group_by="payment")
    assert {r["key"] for r in out["rows"]} == {"Cash", "Credit Card", "unknown"}
    assert out["unknown_pct"] == 25.0
    assert [a["chart"] for a in out["artifact"]] == ["bar"]


def test_yoy_excludes_days_after_now_in_the_earlier_year(tiny: SalesDB) -> None:
    out = tiny.get_sales("ytd", compare="yoy")
    assert out["totals"]["revenue"] == 24.5  # headline stays the asked-for window
    cmp = out["compare"]
    assert cmp["before"]["totals"]["revenue"] == 13.0  # Jun 20 2024 Lemonade not counted
    assert cmp["now"]["start"] == "2025-03-01"  # data starts 2024-03-01: both sides trimmed
    assert cmp["change_pct"]["revenue"] == round(100 * (24.5 - 13) / 13, 1)


def test_compare_keeps_its_keys_when_there_is_nothing_before(tiny: SalesDB) -> None:
    out = tiny.get_sales("2024", group_by="product", compare="yoy")
    assert out["compare"] == {
        "type": "yoy",
        "now": None,
        "before": None,
        "change_pct": None,
        "note": "no data for the earlier period",
    }
    assert {r["revenue_change_pct"] for r in out["rows"]} == {None}


def test_concurrent_calls_get_their_own_results(tiny: SalesDB) -> None:
    """FastMCP runs sync tools on a thread pool; one shared cursor mixed results up."""
    periods = ["2024", "2025", "all"] * 50
    expected = {p: tiny.sales_report(p) for p in set(periods)}
    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(tiny.sales_report, periods))
    assert all(g == expected[p] for p, g in zip(periods, got, strict=True))


def test_reviews_get_product_and_price_from_text(tiny: SalesDB) -> None:
    rows = tiny.con.execute("SELECT product, price FROM reviews ORDER BY date").fetchall()
    assert rows == [("Lemonade", 1.75), ("Lemonade", 1.75), ("Brownie", 7.0), (None, None)]


def test_ratings(tiny: SalesDB) -> None:
    lemonade = tiny.get_ratings("2025", "lemonade")["totals"]
    assert lemonade == {"avg_rating": 1.5, "reviews": 2, "positive_pct": 0.0, "negative_pct": 100.0}
    by_product = tiny.get_ratings("2025", group_by="product")["rows"]
    assert [r["key"] for r in by_product] == ["Brownie", "Lemonade"]  # no-text review dropped


def test_report_quadrants_and_movers(tiny: SalesDB) -> None:
    out = tiny.sales_report("2025")
    quad = {p["product"]: p["quadrant"] for p in out["products"]}
    assert quad == {"Brownie": "star", "Lemonade": "review"}
    assert out["period"]["start"] == "2025-01-01"  # KPIs keep the asked-for window
    assert out["compared"]["before"] == {
        "label": "2024",
        "start": "2024-03-01",  # data starts here, so both sides are trimmed
        "end": "2024-06-13",
        "days": 105,
        "partial": True,
    }
    assert out["up"] == ["Brownie"]
    assert out["price_history"]["Brownie"] == [
        {"price": 6.5, "from": "2024-03-01", "to": "2024-03-01"},
        {"price": 7.0, "from": "2025-03-01", "to": "2025-03-01"},
    ]


# ---- must-pass facts on the real data (SPEC §13) -----------------------------------------


@needs_dataset
def test_cheesecake_total_revenue(real: SalesDB) -> None:
    assert real.get_sales("all", "Cheesecake")["totals"]["revenue"] == pytest.approx(
        15_000, rel=0.01
    )


@needs_dataset
def test_lemonade_2025_rating(real: SalesDB) -> None:
    assert real.get_ratings("2025", "Lemonade")["totals"]["avg_rating"] == 1.37


@needs_dataset
def test_real_yoy_window(real: SalesDB) -> None:
    out = real.get_sales("2025", compare="yoy")
    assert (out["period"]["start"], out["period"]["end"]) == ("2025-01-01", "2025-06-13")
    assert (out["compare"]["before"]["start"], out["compare"]["before"]["end"]) == (
        "2024-01-01",
        "2024-06-13",
    )
    assert out["period"]["partial"]


@needs_dataset
def test_real_null_shares(real: SalesDB) -> None:
    assert real.get_sales("all", group_by="time_of_sale")["unknown_pct"] == pytest.approx(20, abs=1)
    assert real.get_sales("all", group_by="payment")["unknown_pct"] == pytest.approx(11, abs=1)
