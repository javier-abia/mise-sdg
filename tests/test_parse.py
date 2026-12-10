from pathlib import Path

import anydoc
import pytest

from bakers.core.config import Settings
from bakers.ingest.parse import (
    SECTIONS,
    check_template,
    discover,
    normalise_markdown,
    parse,
    text_to_markdown,
)

pytestmark = pytest.mark.unit
DATASET = Path(__file__).parent.parent / Settings(_env_file=None).dataset_dir / "Datasets"
needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="dataset is git-ignored")


def _recipe(sections: tuple[str, ...] = SECTIONS) -> str:
    return "# Lemon Pie\n\n" + "".join(f"## {s}\n\n- x\n\n" for s in sections)


def test_template_passes_all_sections_in_order() -> None:
    assert check_template(_recipe()) == "pass"


def test_template_accepts_qualified_heading() -> None:
    text = _recipe().replace(
        "## Nutritional information", "## Nutritional information (per serving)"
    )
    assert check_template(text) == "pass"


def test_template_fails_missing_section() -> None:
    assert check_template(_recipe(SECTIONS[:5])) == "fail"


def test_template_fails_out_of_order() -> None:
    swapped = (SECTIONS[1], SECTIONS[0], *SECTIONS[2:])
    assert check_template(_recipe(swapped)) == "fail"


def test_template_passes_recipe_repeated_twice() -> None:
    assert check_template(_recipe() + _recipe()) == "pass"


def test_non_recipe_is_not_checked() -> None:
    assert check_template("# Dress code\n\n## Ingredients of a good uniform\n\ntext\n") == "n/a"


def test_docx_bold_headings_become_markdown_headings() -> None:
    md = "**Lemon Pie**\n\n**Ingredients**\n\n- 1 lemon\n\nSome **bold** text\n"
    assert (
        normalise_markdown(md)
        == "# Lemon Pie\n\n## Ingredients\n\n- 1 lemon\n\nSome **bold** text\n"
    )


def test_pdf_title_heading_becomes_h1() -> None:
    assert normalise_markdown("## Lemon Pie\n\n## Ingredients\n").startswith(
        "# Lemon Pie\n\n## Ingredients"
    )


def test_text_layout_is_converted() -> None:
    text = (
        "Lemon Pie\n\nIngredients\nFor the pastry:\n   ●   250 grams flour,\n"
        "       sifted\n   ● 1 egg\n\nPreparation instructions\n   1. Mix it\n      well.\n"
        "   2. Bake.\n\f(Note: an estimate.)\n"
    )
    assert text_to_markdown(text) == (
        "# Lemon Pie\n\n## Ingredients\n\n## For the pastry:\n\n- 250 grams flour, sifted\n"
        "- 1 egg\n\n## Preparation instructions\n\n1. Mix it well.\n2. Bake.\n\n"
        "(Note: an estimate.)\n"
    )


def test_discover_does_not_rely_on_file_naming(tmp_path: Path) -> None:
    for name in ["file_29.docx", "file_001.docx", "notes.md", "sales.csv", "SECRET.pdf"]:
        (tmp_path / name).touch()
    assert [p.name for p in discover(tmp_path)] == [
        "SECRET.pdf",
        "file_001.docx",
        "file_29.docx",
        "notes.md",
    ]


@needs_dataset
@pytest.mark.parametrize("name", ["file_008.pdf", "file_011.pdf"])
def test_known_bad_pdfs_fail_with_anydoc_and_pass_after_fallback(name: str) -> None:
    path = DATASET / name
    assert check_template(normalise_markdown(anydoc.to_markdown(str(path)))) == "fail"
    doc = parse(path)
    assert (doc.parser, doc.template) == ("pdftotext", "pass")


@needs_dataset
def test_every_recipe_in_the_dataset_passes() -> None:
    docs = [parse(p) for p in discover(DATASET)]
    assert not [d.doc_id for d in docs if d.template == "fail"]
    recipes = {d.doc_id for d in docs if d.template == "pass"}
    # 24 bakery recipes + 3 fake ones (029-031) + the secret one
    assert len(recipes) == 28
    assert "file_29" in recipes
