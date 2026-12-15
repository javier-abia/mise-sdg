"""`search_docs` pipeline (SPEC §6) on in-memory Qdrant with a fake embedder and reranker."""

from collections.abc import Sequence

import pytest
from conftest import word_sparse
from fastmcp.exceptions import ToolError
from qdrant_client import QdrantClient

from bakers.core.config import Domain
from bakers.ingest.chunk import Chunk
from bakers.ingest.index import Embedder, sync
from bakers.ingest.parse import SECTIONS
from bakers.mcp import docs
from bakers.mcp.docs import TAU, Options, keyword_section, search

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]
PRODUCTS = ["Lemon Pie", "Apple Pie", "Red Velvet Cake"]


class FakeEmbedder(Embedder):
    def __init__(self) -> None:
        pass

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 1023 for _ in texts]


embed = FakeEmbedder()


class Rerank:
    """Scores a chunk by how many query words it contains; records what it was given."""

    def __init__(self, floor: float = 0.0) -> None:
        self.floor, self.calls = floor, []

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append(list(texts))
        words = set(query.lower().split())
        return [self.floor + sum(w in t.lower() for w in words) for t in texts]


def _recipe(doc_id: str, product: str) -> list[Chunk]:
    return [
        Chunk(
            doc_id=doc_id,
            source=f"{doc_id}.md",
            domain="bakery",
            doc_type="recipe",
            product=product,
            section=s,
            chunk_index=i,
            text=f"{product} — {s}: details",
        )
        for i, s in enumerate(SECTIONS)
    ]


@pytest.fixture(scope="module")
def qdrant() -> QdrantClient:
    q = QdrantClient(":memory:")
    files: dict[str, tuple[Domain, list[Chunk]]] = {
        f"f{i}.md": ("bakery", _recipe(f"f{i}", p)) for i, p in enumerate(PRODUCTS)
    }
    files["hr.md"] = (
        "hr",
        [
            Chunk(
                doc_id="hr",
                source="hr.md",
                domain="hr",
                doc_type="policy",
                chunk_index=0,
                text="Lemon Pie allergen secret hr note",
            )
        ],
    )
    sync(q, embed, files, "m", sparse=word_sparse)
    return q


def test_unknown_product_lists_valid_ones(qdrant: QdrantClient) -> None:
    with pytest.raises(ToolError) as e:
        search(qdrant, embed, Rerank(), ["bakery"], "recipe", product="Cheesecake")
    assert "Cheesecake" in str(e.value)
    assert all(p in str(e.value) for p in PRODUCTS)


def test_product_matches_case_insensitively(qdrant: QdrantClient) -> None:
    out = search(qdrant, embed, Rerank(), ["bakery"], "how to make it", product="lemon pie")
    assert out.status == "ok"
    assert {h.product for h in out.hits} == {"Lemon Pie"}


def test_product_outside_role_searches_without_it(qdrant: QdrantClient) -> None:
    """A role with no products (hr) naming one gets a plain search of its own
    collections, not an error the model can't retry, nor other collections' products."""
    out = search(qdrant, embed, Rerank(), ["hr"], "How do I make lemon pie?", "Lemon Pie")
    assert {h.doc_id for h in out.hits} <= {"hr"}


def test_keywords_add_section_filter(qdrant: QdrantClient) -> None:
    rerank = Rerank()
    out = search(qdrant, embed, rerank, ["bakery"], "Which allergens does Lemon Pie have?")
    # One chunk matches product + section: < 3 hits, so the soft filter adds others,
    # but the filtered hit is ranked into the pool first.
    assert rerank.calls[0][0] == "Lemon Pie — Allergen information: details"
    assert out.hits[0].product == "Lemon Pie"
    assert "Allergen information" in {h.section for h in out.hits}


def test_soft_filters_keep_the_product(qdrant: QdrantClient) -> None:
    """Dropping the section filter must not drop the product the caller named."""
    q = "allergen information details"
    out = search(qdrant, embed, Rerank(), ["bakery"], q, product="Apple Pie")
    assert out.status == "ok"
    assert {h.product for h in out.hits} == {"Apple Pie"}


def test_filters_hold_when_enough_hits(qdrant: QdrantClient) -> None:
    rerank = Rerank()
    search(qdrant, embed, rerank, ["bakery"], "how do I make it", product="Apple Pie")
    assert rerank.calls[0]
    assert all(t.startswith("Apple Pie") for t in rerank.calls[0])


def test_soft_filters_never_leave_role_collections(qdrant: QdrantClient) -> None:
    out = search(qdrant, embed, Rerank(), ["bakery"], "Lemon Pie allergen secret hr note")
    assert {h.collection for h in out.hits} == {"bakery"}


def test_rerank_pool_is_bounded_and_deduped(qdrant: QdrantClient) -> None:
    rerank = Rerank()
    search(qdrant, embed, rerank, ["bakery", "hr"], "details")
    assert len(rerank.calls[0]) == docs.RERANK_POOL
    assert len(set(rerank.calls[0])) == len(rerank.calls[0])


def test_top3_sorted_by_doc_id(qdrant: QdrantClient) -> None:
    out = search(qdrant, embed, Rerank(), ["bakery"], "red velvet cake apple pie lemon")
    assert len(out.hits) == 3
    keys = [(h.doc_id, h.chunk_index) for h in out.hits]
    assert keys == sorted(keys)


def test_below_tau_is_not_found(qdrant: QdrantClient) -> None:
    out = search(qdrant, embed, Rerank(floor=TAU - 10), ["bakery"], "football world cup")
    assert out.status == "not_found"
    assert out.hits == []


def test_no_collections_is_not_found(qdrant: QdrantClient) -> None:
    rerank = Rerank()
    assert search(qdrant, embed, rerank, [], "anything").status == "not_found"
    assert rerank.calls == []


@pytest.mark.parametrize(
    ("query", "section"),
    [
        ("Does it contain nuts?", "Allergen information"),
        ("How many calories?", "Nutritional information"),
        ("How many people does it serve?", "Number of servings"),
        ("How long does it take?", "Preparation time"),
        ("What do I bake it in?", None),
        ("What ingredients does it contain?", "Ingredients"),
        ("How many servings do the Oreo Glazed Donuts make?", "Number of servings"),
    ],
)
def test_keyword_section(query: str, section: str | None) -> None:
    assert keyword_section(query, "Oreo Glazed Donuts") == section


def _pool(qdrant: QdrantClient, query: str, hybrid: bool) -> list[str]:
    rerank = Rerank()
    search(
        qdrant, embed, rerank, ["bakery"], query, opts=Options(hybrid=hybrid), sparse=word_sparse
    )
    return rerank.calls[0]


def test_hybrid_brings_keyword_matches_into_the_pool(qdrant: QdrantClient) -> None:
    """Dense ties everywhere here (one vector for all), so only BM25 can rank the chunk
    that shares the query's words first."""
    target = "Red Velvet Cake — Allergen information: details"
    assert _pool(qdrant, "velvet allergen", hybrid=True)[0] == target


def test_hybrid_keeps_filters_and_collections(qdrant: QdrantClient) -> None:
    out = search(
        qdrant,
        embed,
        Rerank(),
        ["bakery"],
        "Lemon Pie allergen secret hr note",
        product="Apple Pie",
        opts=Options(hybrid=True),
        sparse=word_sparse,
    )
    assert {h.collection for h in out.hits} == {"bakery"}
    assert {h.product for h in out.hits} == {"Apple Pie"}
