import json
import shutil
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from typer.testing import CliRunner

from bakers.cli import app
from bakers.core.config import ManifestEntry, Settings
from bakers.ingest.parse import discover, parse
from bakers.ingest.recipe import (
    Conditional,
    Range,
    Recipe,
    build,
    parse_allergens,
    parse_ingredient,
    sold_products,
    write_secret,
)

pytestmark = pytest.mark.unit
REPO = Path(__file__).parent.parent
DATASET = REPO / Settings(_env_file=None).dataset_dir / "Datasets"
needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="dataset is git-ignored")
SOLD = ["Brownie", "Cheesecake", "Croissant", "Hot Chocolate", "Ice Cream", "Lemonade", "Lemon Pie"]

LEMON_PIE = """# Lemon Pie

## Ingredients

## For the pastry:

- 250 grams plain flour, plus extra for dusting
- 1/2 teaspoon salt
- 2-3 tablespoons milk

## For the filling:

- Zest of 2 large limes
- A pinch of salt
## Preparation time

- Active time: 35 minutes
- Inactive time (chilling and baking): 1 hour 30 minutes
## Utensils needed

- Rolling pin
## Preparation instructions

1. **Make the pastry:** Rub the butter into the flour until the

dough just comes together.

2. Bake for 30-35 minutes.
## Number of servings

- Approximately 12-14 slices
## Nutritional information (per serving)

- Calories: Approximately 450-500 kcal
- Fat: <1g
*(Note: Nutritional information is an estimate.)*

## Allergen information

- Contains: **Wheat (Gluten)**, **Eggs**, **Milk** (from butter).
"""


@pytest.fixture(scope="module")
def pie() -> Recipe:
    return build("file_002", LEMON_PIE, SOLD)


def test_servings_keep_the_range_and_unit(pie: Recipe) -> None:
    assert pie.servings is not None
    assert (pie.servings.min, pie.servings.max, pie.servings.unit) == (12, 14, "slices")


def test_times_are_minutes(pie: Recipe) -> None:
    assert pie.time.active_min == Range(min=35, max=35)
    assert pie.time.inactive_min == Range(min=90, max=90)


def test_nutrition_ranges(pie: Recipe) -> None:
    assert pie.nutrition == {
        "calories_kcal": Range(min=450, max=500),
        "fat_g": Range(min=0, max=1),
    }


def test_ingredients_keep_group_qty_unit_and_note(pie: Recipe) -> None:
    got = [(i.group, i.qty, i.qty_max, i.unit, i.name, i.note) for i in pie.ingredients]
    assert got == [
        ("For the pastry", 250, None, "g", "plain flour", "plus extra for dusting"),
        ("For the pastry", 0.5, None, "tsp", "salt", None),
        ("For the pastry", 2, 3, "tbsp", "milk", None),
        ("For the filling", 2, None, None, "large limes", "zest"),
        ("For the filling", 1, None, "pinch", "salt", None),
    ]


def test_wrapped_step_is_joined(pie: Recipe) -> None:
    assert pie.steps == [
        "Make the pastry: Rub the butter into the flour until the dough just comes together.",
        "Bake for 30-35 minutes.",
    ]


def test_allergens_and_sold_product(pie: Recipe) -> None:
    assert pie.allergens.contains == ["gluten", "eggs", "milk"]
    assert pie.sold_product == "Lemon Pie"
    assert pie.review == []


def test_json_uses_the_spec_field_names(pie: Recipe) -> None:
    data = json.loads(pie.dump())
    assert data["servings"] == {"min": 12, "max": 14, "unit": "slices"}
    assert set(data["allergens"]) == {"contains", "may_contain", "conditional"}


def test_conditional_and_may_contain_allergens() -> None:
    allergens, review = parse_allergens(
        [
            "Contains: Wheat (Gluten), Milk.",
            "If using almond extract, it may contain: Nuts.",
            "If using the egg wash, it also contains: Eggs.",
            "May contain: Soya (check the chocolate). Some may have traces of nuts.",
        ]
    )
    assert allergens.contains == ["gluten", "milk"]
    assert allergens.may_contain == ["soya", "nuts"]
    assert allergens.conditional == [
        Conditional(allergen="nuts", if_="using almond extract"),
        Conditional(allergen="eggs", if_="using the egg wash"),
    ]
    assert review == []


def test_allergen_outside_eu14_goes_to_review() -> None:
    allergens, review = parse_allergens(["Contains: Petroleum Distillates, Milk."])
    assert allergens.contains == ["milk"]
    assert review == ["allergen not in EU-14: Petroleum Distillates"]


def test_unreadable_lines_go_to_review_not_guessed() -> None:
    text = LEMON_PIE.replace("- Approximately 12-14 slices", "- Serves 1 workshop shift")
    recipe = build("x", text)
    assert recipe.servings is None
    assert recipe.review == ["servings: Serves 1 workshop shift"]


def test_allergen_lines_are_never_merged() -> None:
    text = LEMON_PIE.replace(
        "- Contains: **Wheat (Gluten)**, **Eggs**, **Milk** (from butter).",
        "May contain: nuts.\nContains: Milk, Eggs.",
    )
    a = build("x", text).allergens
    assert (a.contains, a.may_contain) == (["milk", "eggs"], ["nuts"])


@pytest.mark.parametrize(
    "line",
    [
        "This recipe is free from nuts but contains milk.",
        "Made in a kitchen that handles milk.",
    ],
)
def test_allergen_sentence_it_cannot_place_goes_to_review(line: str) -> None:
    _, review = parse_allergens([line])
    assert review


def test_every_listed_allergen_is_kept() -> None:
    allergens, _ = parse_allergens(["Contains: Milk & Shellfish", "May contain: Soya, Shellfish"])
    assert "crustaceans" in allergens.contains and "milk" in allergens.contains
    assert "soya" in allergens.may_contain


def test_free_from_line_is_no_allergen() -> None:
    allergens, review = parse_allergens(["This recipe is free from common allergens (milk, eggs)."])
    assert (allergens.contains, allergens.may_contain, review) == ([], [], [])


def test_ingredient_without_quantity() -> None:
    i = parse_ingredient("Optional: ground cinnamon for dusting")
    assert (i.qty, i.unit, i.name, i.note) == (
        None,
        None,
        "ground cinnamon for dusting",
        "optional",
    )


def test_duplicate_recipe_is_read_once() -> None:
    twice = LEMON_PIE + LEMON_PIE.replace("# Lemon Pie", "## Lemon Pie")
    assert build("x", twice).ingredients == build("x", LEMON_PIE).ingredients


# Secret -------------------------------------------------------------------------------


def test_secret_is_encrypted_and_round_trips(pie: Recipe, tmp_path: Path) -> None:
    key = Fernet.generate_key()
    paths = write_secret(tmp_path, key, pie, LEMON_PIE)
    for p in paths:
        assert b"Lemon" not in p.read_bytes()
        assert p.stat().st_mode & 0o777 == 0o600
    json_file, text_file = paths
    f = Fernet(key)
    assert Recipe.model_validate_json(f.decrypt(json_file.read_bytes())) == pie
    assert f.decrypt(text_file.read_bytes()).decode() == LEMON_PIE


def test_secret_entry_must_be_excluded() -> None:
    with pytest.raises(ValueError, match="secret file"):
        ManifestEntry(sha256="0" * 64, include=False, reason="x", secret=True)


# Real dataset -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def recipes() -> dict[str, Recipe]:
    sold = sold_products(DATASET / "bakery_sales_data.csv")
    docs = [parse(p) for p in discover(DATASET)]
    return {d.doc_id: build(d.doc_id, d.text, sold) for d in docs if d.template == "pass"}


@needs_dataset
def test_019_conditional_allergens(recipes: dict[str, Recipe]) -> None:
    a = recipes["file_019"].allergens
    assert (a.contains, a.may_contain) == (["gluten", "milk"], [])
    assert [(c.allergen, c.if_) for c in a.conditional] == [
        ("nuts", "using almond extract"),
        ("eggs", "using the egg wash"),
    ]


@needs_dataset
def test_real_recipes_parse_with_nothing_to_review(recipes: dict[str, Recipe]) -> None:
    fakes = {"file_29", "file_030", "file_031"}
    assert {k: r.review for k, r in recipes.items() if k not in fakes and r.review} == {}
    assert all(recipes[k].review for k in fakes)


@needs_dataset
def test_sold_products_link_six_recipes_and_the_secret(recipes: dict[str, Recipe]) -> None:
    assert {k: r.sold_product for k, r in recipes.items() if r.sold_product} == {
        "file_001": "Ice Cream",
        "file_002": "Lemon Pie",
        "file_004": "Hot Chocolate",
        "file_005": "Brownie",
        "file_008": "Croissant",
        "file_014": "Lemonade",
        "SDG_SECRET_CAKE_RECIPE": "Cheesecake",
    }


@needs_dataset
def test_ingest_writes_public_json_and_only_ciphertext_for_the_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("BAKERS_SECRETS_DIR", str(tmp_path / "secrets"))
    monkeypatch.setenv("BAKERS_DATA_DIR", str(tmp_path / "data"))
    assert CliRunner().invoke(app, ["secrets", "init"]).exit_code == 0
    result = CliRunner().invoke(app, ["ingest", "--no-index"])
    assert result.exit_code == 0, result.output

    public = sorted(p.stem for p in (tmp_path / "data" / "recipes").glob("*.json"))
    assert len(public) == 24 and "SDG_SECRET_CAKE_RECIPE" not in public
    assert not {"file_29", "file_030", "file_031"} & set(public)
    key = (tmp_path / "secrets" / "fernet_key").read_bytes()
    f = Fernet(key)
    secret = Recipe.model_validate_json(
        f.decrypt((tmp_path / "data" / "secret" / "recipe.json.fernet").read_bytes())
    )
    assert secret.sold_product == "Cheesecake"
    text = f.decrypt((tmp_path / "data" / "secret" / "recipe.md.fernet").read_bytes()).decode()
    assert secret.steps[0] in text
    # Nothing unique to the secret (title, steps) in plaintext, on disk or in the output.
    # Taken from the decrypted copy, so the repo holds no fragment of the recipe.
    lines = [secret.product, *secret.steps]
    files = [
        p.read_text() for p in (tmp_path / "data").rglob("*") if p.suffix in {".json", ".yaml"}
    ]
    leaks = [ln for ln in lines if any(ln in blob for blob in [*files, result.output])]
    assert len(lines) > 10 and leaks == []


@needs_dataset
def test_ingest_fails_when_the_secret_file_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)
    data = tmp_path / "ds" / "Datasets"
    shutil.copytree(DATASET, data)
    with (data / "SDG_SECRET_CAKE_RECIPE.pdf").open("ab") as fh:
        fh.write(b"\n")
    monkeypatch.setenv("BAKERS_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.setenv("BAKERS_SECRETS_DIR", str(tmp_path / "secrets"))
    monkeypatch.setenv("BAKERS_DATA_DIR", str(tmp_path / "data"))
    assert CliRunner().invoke(app, ["secrets", "init"]).exit_code == 0
    result = CliRunner().invoke(app, ["ingest", "--no-index"])
    assert result.exit_code == 1
    assert "secret file missing or changed" in result.output
    assert not (tmp_path / "data" / "secret").exists()
