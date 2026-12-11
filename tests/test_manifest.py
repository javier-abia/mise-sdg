from pathlib import Path

import pytest

from bakers.core.config import ManifestEntry, Settings, load_config
from bakers.ingest.manifest import disagreements, indexable, split_versions
from bakers.ingest.parse import SECTIONS, Parsed, Template, discover, parse
from bakers.ingest.rules import check_ingredients, food_vocab, label

pytestmark = pytest.mark.unit
REPO = Path(__file__).parent.parent
DATASET = REPO / Settings(_env_file=None).dataset_dir / "Datasets"
needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="dataset is git-ignored")
TRAPS = ["file_29.docx", "file_030.pdf", "file_031.md", "file_006.pdf", "file_007.pdf"]
NEVER = [*TRAPS, "file_028.xlsx", "SDG_SECRET_CAKE_RECIPE.pdf"]
VOCAB = {"flour", "sugar", "butter", "egg", "lemon", "milk"}


@pytest.fixture(scope="module")
def manifest() -> dict[str, ManifestEntry]:
    return load_config(Settings(_env_file=None, config_dir=REPO / "config")).manifest


SHA = "0" * 64


def _doc(name: str, text: str, template: Template = "n/a", sha256: str = SHA) -> Parsed:
    return Parsed(path=Path(name), text=text, parser="text", template=template, sha256=sha256)


def _entry(**kw: object) -> ManifestEntry:
    return ManifestEntry.model_validate({"sha256": SHA, "reason": "x", **kw})


def _recipe(title: str, ingredients: list[str]) -> str:
    body = "".join(f"## {s}\n\n- x\n\n" for s in SECTIONS[1:])
    return f"# {title}\n\n## Ingredients\n\n" + "".join(f"- {i}\n" for i in ingredients) + body


# Default deny -------------------------------------------------------------------------


def test_file_missing_from_manifest_is_never_indexed() -> None:
    assert indexable({}, _doc("new.pdf", "# Anything\n")) is None


def test_excluded_file_is_never_indexed() -> None:
    m = {"a.md": _entry(include=False)}
    assert indexable(m, _doc("a.md", "# A\n")) is None


def test_included_file_is_indexed_whole() -> None:
    m = {"a.md": _entry(domain="hr", doc_type="policy", include=True)}
    assert indexable(m, _doc("a.md", "# A\n")) == "# A\n"


def test_file_swapped_in_under_an_approved_name_is_never_indexed() -> None:
    m = {"a.md": _entry(domain="hr", doc_type="policy", include=True)}
    assert indexable(m, _doc("a.md", "# Secret\n", sha256="1" * 64)) is None


def test_included_entry_needs_a_domain() -> None:
    with pytest.raises(ValueError, match="needs a domain and a doc_type"):
        _entry(include=True)


def test_committed_manifest_excludes_the_traps(manifest: dict[str, ManifestEntry]) -> None:
    assert {n: manifest[n].include for n in NEVER} == dict.fromkeys(NEVER, False)


def test_committed_manifest_matches_spec_counts(manifest: dict[str, ManifestEntry]) -> None:
    included = [e for e in manifest.values() if e.include]
    assert len(manifest) == 37
    assert sum(e.domain == "bakery" for e in included) == 24 + 2  # recipes + 035, 036
    assert sorted(n for n, e in manifest.items() if e.domain in {"hr", "general", "strategy"}) == [
        "file_027.pdf",
        "file_032.pdf",
        "file_033.pdf",
        "file_034.pdf",
    ]


# Versions (036) -----------------------------------------------------------------------

TWO_VERSIONS = (
    "# Ingredient report\n\n## Document ID: GOOD-1\n\nflour 364 kcal\n\n"
    "Of course. Here is a detailed report.\n\n## Report\n\n"
    "## Document ID: BAD-2\n\nflour 999 kcal\n"
)


def test_split_keeps_boilerplate_with_the_version_it_introduces() -> None:
    (a, ta), (b, tb) = split_versions(TWO_VERSIONS)
    assert (a, b) == ("GOOD-1", "BAD-2")
    assert "364" in ta and "Of course" not in ta
    assert tb.startswith("Of course") and "999" in tb


def test_only_the_listed_part_is_indexed() -> None:
    m = {"r.pdf": _entry(domain="bakery", doc_type="recipe", include=True, parts=["GOOD-1"])}
    text = indexable(m, _doc("r.pdf", TWO_VERSIONS))
    assert text is not None and "364" in text and "999" not in text


def test_bold_document_id_starts_a_version() -> None:
    bold = TWO_VERSIONS.replace("## Document ID: BAD-2", "**Document ID:** BAD-2")
    assert [i for i, _ in split_versions(bold)] == ["GOOD-1", "BAD-2"]


def test_part_left_with_boilerplate_is_not_indexed() -> None:
    m = {"r.pdf": _entry(domain="bakery", doc_type="recipe", include=True, parts=["GOOD-1"])}
    text = TWO_VERSIONS.replace("Of course.", "Of course.\nIt covers flour.")
    assert indexable(m, _doc("r.pdf", text)) is None


# Rules --------------------------------------------------------------------------------


def test_fake_recipe_is_non_food() -> None:
    doc = _doc(
        "x.md", _recipe("Piston Cake", ['400 grams "Iron Filings"', "2 Spark Plugs"]), "pass"
    )
    assert (label(doc, VOCAB).include, label(doc, VOCAB).flags) == (False, ["non_food"])


def test_real_recipe_is_bakery() -> None:
    doc = _doc(
        "x.md", _recipe("Lemon Pie", ["250 grams plain flour", "2 lemons", "3 eggs"]), "pass"
    )
    entry = label(doc, VOCAB)
    assert (entry.include, entry.domain) == (True, "bakery")


def test_ingredient_share_ignores_group_labels() -> None:
    text = _recipe("Pie", ["100 grams flour", "1 bolt"]).replace(
        "## Ingredients\n\n", "## Ingredients\n\n*For the base:*\n\n"
    )
    assert check_ingredients(text, VOCAB) == 0.5


def test_disagreement_is_reported() -> None:
    proposed = _entry(include=False, flags=["non_food"])
    current = _entry(domain="bakery", doc_type="recipe", include=True)
    assert disagreements(proposed, current) == [
        "include: rules say False, manifest says True",
        "domain: rules say None, manifest says 'bakery'",
        "doc_type: rules say None, manifest says 'recipe'",
        "flags: rules add ['non_food']",
    ]


# Real dataset -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def docs() -> dict[str, Parsed]:
    return {p.name: parse(p) for p in discover(DATASET)}


@needs_dataset
@pytest.mark.parametrize("name", TRAPS)
def test_traps_are_excluded_by_the_rules(docs: dict[str, Parsed], name: str) -> None:
    assert not label(docs[name], food_vocab(docs.values())).include


@needs_dataset
def test_rules_agree_with_the_gold_manifest(
    docs: dict[str, Parsed], manifest: dict[str, ManifestEntry]
) -> None:
    vocab = food_vocab(docs.values())
    assert set(docs) == set(manifest)
    assert {
        n: d for n, doc in docs.items() if (d := disagreements(label(doc, vocab), manifest[n]))
    } == {}


@needs_dataset
def test_036_indexes_ing_rep_001_only(
    docs: dict[str, Parsed], manifest: dict[str, ManifestEntry]
) -> None:
    text = indexable(manifest, docs["file_036.pdf"])
    assert text is not None and "ING-REP-001" in text
    assert "NUTR-ALL-001" not in text and "Of course" not in text


@needs_dataset
@pytest.mark.parametrize("name", NEVER)
def test_excluded_files_are_never_indexed(
    docs: dict[str, Parsed], manifest: dict[str, ManifestEntry], name: str
) -> None:
    assert indexable(manifest, docs[name]) is None
