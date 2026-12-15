"""Kitchen tools (SPEC §8): recipe lookup, scaling, unit conversion, allergen filter."""

import pytest
from fastmcp.exceptions import ToolError
from test_recipe import DATASET, needs_dataset

from bakers.ingest.parse import parse
from bakers.ingest.recipe import (
    Allergens,
    Conditional,
    Ingredient,
    Range,
    Recipe,
    Servings,
    Time,
    parse_allergens,
)
from bakers.kitchen.recipes import Kitchen
from bakers.kitchen.units import UnitTables, convert, read_units

pytestmark = pytest.mark.unit

# The shape of 028 as AnyDoc renders it (three sheets, one table each), trimmed.
WORKBOOK = """# Volume

| Imperial/US Measure | Ammount | Abbreviation | Metric Equivalent (mL) |
| --- | --- | --- | --- |
| 1 Teaspoon | 1 | tsp | 5 mL |
| 1 Tablespoon (3 tsp) | 1 | tbsp | 15 mL |
| 1 Fluid Ounce (2 tbsp) | 1 | fl oz | 30 mL |
| 1/3 Cup | 0.33 | c | 80 mL |
| 1 Cup | 1 | c | 240 mL |
| 1 Quart (4 cups) | 1 | qt | 950 mL (0.95 L) |

## Cup Conversion

| Ingredient | 1 Cup Equivalent (grams) |
| --- | --- |
| All-Purpose Flour | 125 g |
| Butter | 227 g |
| Icing / Powdered Sugar | 125 g |
| Almonds (whole) | 140 g |
| Almonds (ground/flour) | 120 g |

## Weight

| Ounce (oz) | Gram (g) |
| --- | --- |
| 1 ounce | 28 g |
| 8 ounces (1/2 pound) | 227 g |
| 16 ounces (1 pound) | 454 g |
"""


@pytest.fixture(scope="module")
def units() -> UnitTables:
    t = read_units("file_028", WORKBOOK)
    assert t is not None
    return t


def recipe(doc_id: str, product: str, **kw: object) -> Recipe:
    return Recipe.model_validate({"doc_id": doc_id, "product": product, **kw})


@pytest.fixture(scope="module")
def kitchen() -> Kitchen:
    pie = recipe(
        "file_002",
        "Lemon Pie",
        sold_product="Lemon Pie",
        servings=Servings(min=8, max=8, unit="servings"),
        ingredients=[
            Ingredient(qty=250, unit="g", name="plain flour"),
            Ingredient(qty=2, qty_max=3, unit="tbsp", name="milk"),
            Ingredient(name="icing sugar", note="to dust"),
        ],
        allergens=Allergens(contains=["gluten", "eggs", "milk"]),
        time=Time(active_min=Range(min=35, max=35), inactive_min=Range(min=90, max=90)),
        review=["time: something"],
    )
    tatin = recipe(
        "file_016",
        "Peach Tarte Tatin",
        servings=Servings(min=6, max=8, unit="servings"),
        ingredients=[Ingredient(qty=200, unit="g", name="butter")],
        allergens=Allergens(contains=["gluten", "milk"]),
    )
    cherry = recipe(
        "file_019",
        "Cherry Pie",
        allergens=Allergens(
            contains=["gluten"],
            conditional=[Conditional(allergen="nuts", if_="using almond extract")],
        ),
    )
    brownie = recipe(
        "file_005",
        "Classic Chocolate Brownies",
        sold_product="Brownie",
        allergens=Allergens(contains=["eggs"], may_contain=["nuts"]),
    )
    granita = recipe("file_013", "Watermelon Granita")
    return Kitchen({r.doc_id: r for r in (pie, tatin, cherry, brownie, granita)})


# get_recipe ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Lemon Pie", "lemon pie", "file_002"])
def test_get_recipe_by_title_or_doc_id(kitchen: Kitchen, name: str) -> None:
    assert kitchen.get_recipe(name).doc_id == "file_002"


def test_get_recipe_by_sold_product(kitchen: Kitchen) -> None:
    assert kitchen.get_recipe("Brownie").doc_id == "file_005"


def test_get_recipe_drops_the_ingest_review_notes(kitchen: Kitchen) -> None:
    assert kitchen.get_recipe("Lemon Pie").review == []


def test_recipe_json_adds_the_total_time(kitchen: Kitchen) -> None:
    time = kitchen.recipe_json("Lemon Pie")["time"]
    assert time["total_min"] == {"min": 125, "max": 125}
    assert time["inactive_min"] == {"min": 90, "max": 90}


def test_recipe_json_total_time_keeps_a_range_and_skips_missing_parts() -> None:
    k = Kitchen(
        {
            "a": recipe(
                "a",
                "A",
                time=Time(active_min=Range(min=15, max=15), inactive_min=Range(min=240, max=360)),
            ),
            "b": recipe("b", "B", time=Time(active_min=Range(min=10, max=10))),
            "c": recipe("c", "C"),
        }
    )
    assert k.recipe_json("a")["time"]["total_min"] == {"min": 255, "max": 375}
    assert k.recipe_json("b")["time"]["total_min"] == {"min": 10, "max": 10}
    assert "total_min" not in k.recipe_json("c")["time"]


def test_unknown_or_secret_recipe_lists_the_public_ones(kitchen: Kitchen) -> None:
    for name in ("Cheesecake", "SDG_SECRET_CAKE_RECIPE"):
        with pytest.raises(ToolError, match=r"no recipe for .*Recipes: .*Lemon Pie"):
            kitchen.get_recipe(name)


# scale_recipe -------------------------------------------------------------------------


def test_scale_multiplies_every_quantity(kitchen: Kitchen) -> None:
    s = kitchen.scale_recipe("file_002", 4)
    assert s.factor == 0.5
    assert [(i.qty, i.qty_max) for i in s.ingredients] == [(125, None), (1, 1.5), (None, None)]
    assert s.note == "No quantity given, adjust to taste: icing sugar."


def test_scale_a_range_from_the_lower_end_and_say_so(kitchen: Kitchen) -> None:
    s = kitchen.scale_recipe("file_016", 12)
    assert s.factor == 2 and s.ingredients[0].qty == 400
    assert s.note == "The recipe makes 6-8 servings; scaled from the lower end (6)."


def test_scale_needs_servings(kitchen: Kitchen) -> None:
    with pytest.raises(ToolError, match="no number of servings"):
        kitchen.scale_recipe("file_019", 4)
    for bad in (0, float("nan")):
        with pytest.raises(ToolError, match="positive"):
            kitchen.scale_recipe("file_002", bad)


# convert_units ------------------------------------------------------------------------


def test_reads_the_three_sheets(units: UnitTables) -> None:
    assert units.volume_ml == {"tsp": 5, "tbsp": 15, "fl oz": 30, "cup": 240, "quart": 950}
    assert units.weight_g == {"lb": 454, "oz": 454 / 16}
    assert units.cup_g["Butter"] == 227


@pytest.mark.parametrize(
    ("qty", "src", "dst", "out", "sheets"),
    [
        (3, "tbsp", "ml", 45, ["Volume"]),
        (2, "cups", "tsp", 96, ["Volume"]),
        (8, "ounces", "g", 227, ["Weight"]),
        (1, "kg", "lb", 2.2, ["Weight"]),
        (1500, "ml", "L", 1.5, []),
    ],
)
def test_same_kind_conversions(
    units: UnitTables, qty: float, src: str, dst: str, out: float, sheets: list[str]
) -> None:
    c = convert(units, qty, src, dst)
    assert (c.status, c.qty) == ("ok", out)
    assert c.sources == [f"file_028 §{s}" for s in sheets]


@pytest.mark.parametrize(
    ("qty", "src", "dst", "ingredient", "row", "out"),
    [
        (2, "cups", "g", "all-purpose flour", "All-Purpose Flour", 250),
        (1, "cup", "grams", "unsalted butter", "Butter", 227),
        (0.5, "cup", "g", "powdered sugar", "Icing / Powdered Sugar", 62.5),
        (1, "cup", "g", "icing sugar", "Icing / Powdered Sugar", 125),
        (1, "cup", "g", "plain flour", "All-Purpose Flour", 125),
        (1, "cup", "g", "ground almonds", "Almonds (ground/flour)", 120),
        (250, "g", "cups", "Butter", "Butter", 1.1),
        (2, "tbsp", "oz", "butter", "Butter", 1),
    ],
)
def test_volume_weight_uses_the_cup_table(
    units: UnitTables, qty: float, src: str, dst: str, ingredient: str, row: str, out: float
) -> None:
    c = convert(units, qty, src, dst, ingredient)
    assert (c.status, c.ingredient, c.qty) == ("ok", row, out)
    assert "file_028 §Cup Conversion" in c.sources


def test_cups_to_grams_for_an_unknown_ingredient_is_refused(units: UnitTables) -> None:
    c = convert(units, 1, "cup", "g", "rice")
    assert (c.status, c.qty) == ("refused", None)
    assert c.reason and "'rice'" in c.reason and "Butter" in c.reason


@pytest.mark.parametrize(
    "ingredient", ["rice", "peanut butter", "almond extract", "buttermilk", "white chocolate chips"]
)
def test_a_different_ingredient_is_refused_not_matched_to_a_row(
    units: UnitTables, ingredient: str
) -> None:
    assert convert(units, 1, "cup", "g", ingredient).status == "refused"


def test_small_results_keep_three_significant_figures(units: UnitTables) -> None:
    assert convert(units, 1, "tsp", "quart").qty == 0.00526


@pytest.mark.parametrize("qty", [0, -1, float("nan"), float("inf")])
def test_qty_must_be_positive(units: UnitTables, qty: float) -> None:
    with pytest.raises(ToolError, match="positive"):
        convert(units, qty, "cup", "g", "butter")


def test_volume_weight_without_ingredient_or_ambiguous_is_an_error(units: UnitTables) -> None:
    with pytest.raises(ToolError, match="needs `ingredient`"):
        convert(units, 1, "cup", "g")
    with pytest.raises(ToolError, match="ambiguous"):
        convert(units, 1, "cup", "g", "almonds")


def test_unknown_unit_lists_the_valid_ones(units: UnitTables) -> None:
    with pytest.raises(ToolError, match=r"unknown unit 'stone'. Valid units: .*cup"):
        convert(units, 1, "stone", "g")


# find_by_allergen ---------------------------------------------------------------------


def test_exclude_drops_contains_may_contain_and_conditional(kitchen: Kitchen) -> None:
    r = kitchen.find_by_allergen("nuts")
    assert r.recipes == ["Lemon Pie", "Watermelon Granita", "Peach Tarte Tatin"]
    assert [(m.product, m.how, m.detail) for m in r.matches] == [
        ("Classic Chocolate Brownies", "may contain", None),
        ("Cherry Pie", "conditional", "using almond extract"),
    ]


def test_an_allergen_ingest_could_not_place_is_not_ruled_out() -> None:
    allergens, review = parse_allergens(["Contains: Wheat. Made in a kitchen that handles nuts."])
    k = Kitchen({"x": recipe("x", "X", allergens=allergens, review=review)})
    r = k.find_by_allergen("nuts")
    assert r.recipes == []
    assert {m.how for m in r.matches} == {"unreviewed"}


def test_include_lists_recipes_with_it(kitchen: Kitchen) -> None:
    r = kitchen.find_by_allergen("gluten", exclude=False)
    assert r.recipes == ["Lemon Pie", "Peach Tarte Tatin", "Cherry Pie"]
    assert {m.how for m in r.matches} == {"contains"}


@pytest.mark.parametrize(
    ("word", "eu14"), [("dairy", "milk"), ("almonds", "nuts"), ("nut", "nuts"), ("Eggs", "eggs")]
)
def test_allergen_words_map_to_eu14(kitchen: Kitchen, word: str, eu14: str) -> None:
    assert kitchen.find_by_allergen(word).allergens == [eu14]


def test_unknown_allergen_lists_eu14(kitchen: Kitchen) -> None:
    with pytest.raises(ToolError, match="EU-14 allergens: gluten"):
        kitchen.find_by_allergen("chocolate")


# Real dataset -------------------------------------------------------------------------


@needs_dataset
def test_reads_028() -> None:
    t = read_units("file_028", parse(DATASET / "file_028.xlsx").text)
    assert t is not None
    assert len(t.volume_ml) == 7 and len(t.cup_g) == 17 and set(t.weight_g) == {"oz", "lb"}
    assert convert(t, 2, "cups", "g", "bread flour").qty == 260
