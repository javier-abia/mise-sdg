from pathlib import Path

import pytest

from bakers.core.config import Settings, load_config
from bakers.ingest.chunk import MAX_TOKENS, Chunk, dedupe, doc_chunks, recipe_chunks, tokens
from bakers.ingest.manifest import indexable
from bakers.ingest.parse import SECTIONS, discover, parse
from bakers.ingest.recipe import build

pytestmark = pytest.mark.unit
REPO = Path(__file__).parent.parent
DATASET = REPO / Settings(_env_file=None).dataset_dir / "Datasets"
needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="dataset is git-ignored")

PIE = "# Pie\n\n" + "".join(
    f"## {s}\n\n- {'Contains: Wheat (Gluten), Eggs.' if s == SECTIONS[-1] else 'x'}\n\n"
    for s in SECTIONS
)


def _doc(markdown: str) -> list[Chunk]:
    return doc_chunks("d", "d.pdf", "hr", "policy", markdown)


def test_recipe_gets_one_chunk_per_section_prefixed_with_the_title() -> None:
    chunks = recipe_chunks("pie.md", "bakery", PIE, build("pie", PIE))
    assert [c.section for c in chunks] == list(SECTIONS)
    assert chunks[-1].text == "Pie — Allergen information:\n- Contains: Wheat (Gluten), Eggs."
    assert {c.product for c in chunks} == {"Pie"}
    assert chunks[0].allergens == ["gluten", "eggs"]
    assert [c.chunk_index for c in chunks] == list(range(7))


def test_recipe_section_keeps_its_ingredient_groups() -> None:
    md = PIE.replace("## Ingredients\n\n- x", "## Ingredients\n\n*For the base:*\n\n- 1 egg")
    first = recipe_chunks("pie.md", "bakery", md, build("pie", md))[0]
    assert first.text == "Pie — Ingredients:\nFor the base:\n- 1 egg"


def test_long_document_splits_by_heading_within_the_budget() -> None:
    para = "word " * 150  # ~300 tokens on its own
    md = f"# Policy\n\n## 1. Short\n\nOne line.\n\n## 2. Long\n\n{para}\n\n{para}\n"
    chunks = _doc(md)
    assert all(tokens(c.text) <= MAX_TOKENS for c in chunks)
    assert chunks[0].text.startswith("Policy — 1. Short:\nOne line.")
    # Every piece of the long section repeats its heading.
    assert [c.section for c in chunks[-2:]] == ["2. Long", "2. Long"]
    assert all(c.text.startswith("Policy — 2. Long:\n") for c in chunks[-2:])


def test_small_sections_are_packed_together() -> None:
    chunks = _doc("# P\n\n## A\n\nalpha\n\n## B\n\nbeta\n")
    assert len(chunks) == 1
    assert chunks[0].text == "P — A:\nalpha\n\n## B\nbeta"


def test_overlong_line_is_cut_at_spaces() -> None:
    chunks = _doc("# P\n\n## A\n\n" + "abc " * 400 + "\n")
    assert len(chunks) > 1 and all(tokens(c.text) <= MAX_TOKENS for c in chunks)


def test_table_of_contents_is_dropped() -> None:
    md = (
        "# Table of Contents\n\n## Module 1: Intro\n\n1.1 Policy\n\n## Module 2: Hygiene\n\n"
        "## Module 1: Intro\n\n## 1.1 Policy\n\nReal text.\n"
    )
    chunks = _doc(md)
    assert len(chunks) == 1
    assert chunks[0].section == "Module 1: Intro / 1.1 Policy"
    assert "Hygiene" not in chunks[0].text and "Real text." in chunks[0].text


def test_list_toc_ends_at_the_first_heading_it_lists() -> None:
    md = (
        "# Policy\n\n## Contents\n\n- Scope\n- Rules\n\n## Scope\n\nAll staff.\n\n"
        "## Rules\n\nBe kind.\n"
    )
    text = "\n".join(c.text for c in _doc(md))
    assert "All staff." in text and "Be kind." in text and "- Scope" not in text


def test_contents_section_that_is_not_a_toc_is_kept() -> None:
    md = "# Kit\n\n## Contents\n\nOne whisk.\n\n## Use\n\nWhisk well.\n"
    text = "\n".join(c.text for c in _doc(md))
    assert "One whisk." in text and "Whisk well." in text


def test_text_under_the_title_is_kept() -> None:
    chunks = _doc("# Leave Policy\n\nEveryone gets 25 days.\n\n## Scope\n\nAll staff.\n")
    assert chunks[0].text.startswith("Leave Policy — Everyone gets 25 days.")
    assert chunks[0].section is None


def test_recipe_payload_lists_may_contain_and_conditional_allergens() -> None:
    md = PIE.replace(
        "- Contains: Wheat (Gluten), Eggs.",
        "- Contains: Wheat (Gluten).\n- May contain: Nuts.\n"
        "- If using tahini, it also contains: Sesame.",
    )
    c = recipe_chunks("pie.md", "bakery", md, build("pie", md))[0]
    assert (c.allergens, c.may_contain) == (["gluten"], ["nuts", "sesame"])


def test_dedupe_drops_repeats_within_a_document_only() -> None:
    def c(doc_id: str, text: str, i: int) -> Chunk:
        return Chunk(
            doc_id=doc_id, source="s", domain="hr", doc_type="policy", chunk_index=i, text=text
        )

    kept = dedupe([c("a", "x", 0), c("a", "x", 1), c("a", "y", 2), c("b", "x", 0)])
    assert [(k.doc_id, k.text, k.chunk_index) for k in kept] == [
        ("a", "x", 0),
        ("a", "y", 1),
        ("b", "x", 0),
    ]


# Real dataset -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chunks() -> dict[str, list[Chunk]]:
    manifest = load_config(Settings(_env_file=None, config_dir=REPO / "config")).manifest
    out = {}
    for p in discover(DATASET):
        doc, entry = parse(p), manifest.get(p.name)
        text = indexable(manifest, doc)
        if text is None or entry is None or entry.domain is None or entry.doc_type is None:
            continue
        if entry.doc_type == "recipe":
            out[doc.doc_id] = recipe_chunks(p.name, entry.domain, text, build(doc.doc_id, text))
        else:
            out[doc.doc_id] = doc_chunks(doc.doc_id, p.name, entry.domain, entry.doc_type, text)
    return out


@needs_dataset
def test_every_approved_file_is_chunked_within_the_budget(
    chunks: dict[str, list[Chunk]],
) -> None:
    assert len(chunks) == 30
    flat = [c for cs in chunks.values() for c in cs]
    assert max(tokens(c.text) for c in flat) <= MAX_TOKENS
    assert all(c.text.strip() for c in flat)


@needs_dataset
def test_035_has_no_table_of_contents(chunks: dict[str, list[Chunk]]) -> None:
    text = "\n".join(c.text for c in chunks["file_035"])
    assert "Table of Contents" not in text
    assert "Roles and Responsibilities **Module 2" not in text  # a TOC-only line


@needs_dataset
def test_022_holds_its_recipe_once(chunks: dict[str, list[Chunk]]) -> None:
    sections = [c.section for c in dedupe(chunks["file_022"])]
    assert sorted(set(sections), key=SECTIONS.index) == list(SECTIONS)
    assert sections.count("Ingredients") == 1
