from collections.abc import Sequence

import pytest
from conftest import word_sparse
from qdrant_client import QdrantClient, models

from bakers.core.config import Domain
from bakers.ingest.chunk import Chunk
from bakers.ingest.index import BM25, DENSE, DOMAINS, Embedder, has_bm25, sync

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]
MODEL = "bge-m3"


class FakeEmbedder(Embedder):
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0] + [0.0] * 1023 for _ in texts]


class Crash(Exception):
    pass


class CrashingEmbedder(Embedder):
    def __init__(self) -> None:
        pass

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        raise Crash


def _chunks(doc_id: str, domain: Domain, *texts: str) -> tuple[Domain, list[Chunk]]:
    return domain, [
        Chunk(
            doc_id=doc_id,
            source=f"{doc_id}.pdf",
            domain=domain,
            doc_type="policy",
            chunk_index=i,
            text=t,
        )
        for i, t in enumerate(texts)
    ]


@pytest.fixture
def qdrant() -> QdrantClient:
    return QdrantClient(":memory:")


def _docs(q: QdrantClient, domain: str) -> list[tuple[str, str]]:
    points, _ = q.scroll(domain, limit=100)
    return sorted((p.payload["doc_id"], p.payload["text"]) for p in points if p.payload)


def _run(q: QdrantClient, files: dict[str, tuple[Domain, list[Chunk]]], model: str = MODEL):
    return sync(q, FakeEmbedder(), files, model, sparse=word_sparse)


def test_one_collection_per_domain(qdrant: QdrantClient) -> None:
    _run(qdrant, {"a.pdf": _chunks("a", "hr", "x")})
    assert {c.name for c in qdrant.get_collections().collections} == set(DOMAINS)
    assert _docs(qdrant, "hr") == [("a", "x")]
    assert _docs(qdrant, "bakery") == []


def test_second_run_does_nothing(qdrant: QdrantClient) -> None:
    files = {"a.pdf": _chunks("a", "hr", "x", "y"), "b.pdf": _chunks("b", "bakery", "z")}
    embed = FakeEmbedder()
    first = sync(qdrant, embed, files, MODEL, sparse=word_sparse)
    second = sync(qdrant, embed, files, MODEL, sparse=word_sparse)
    assert first.indexed == {"a.pdf": 2, "b.pdf": 1}
    assert (second.indexed, second.skipped, second.removed) == ({}, ["a.pdf", "b.pdf"], [])
    assert embed.calls == 2


def test_changed_file_replaces_its_points(qdrant: QdrantClient) -> None:
    _run(qdrant, {"a.pdf": _chunks("a", "hr", "x", "y")})
    report = _run(qdrant, {"a.pdf": _chunks("a", "hr", "new")})
    assert report.indexed == {"a.pdf": 1}
    assert _docs(qdrant, "hr") == [("a", "new")]


def test_new_embedding_model_reindexes(qdrant: QdrantClient) -> None:
    files = {"a.pdf": _chunks("a", "hr", "x")}
    _run(qdrant, files)
    assert _run(qdrant, files, model="other").indexed == {"a.pdf": 1}
    assert _docs(qdrant, "hr") == [("a", "x")]


def test_file_moved_to_another_domain_leaves_the_old_one(qdrant: QdrantClient) -> None:
    _run(qdrant, {"a.pdf": _chunks("a", "bakery", "x")})
    _run(qdrant, {"a.pdf": _chunks("a", "strategy", "x")})
    assert (_docs(qdrant, "bakery"), _docs(qdrant, "strategy")) == ([], [("a", "x")])


def test_file_dropped_from_the_manifest_is_deleted(qdrant: QdrantClient) -> None:
    _run(qdrant, {"a.pdf": _chunks("a", "hr", "x"), "b.pdf": _chunks("b", "hr", "y")})
    report = _run(qdrant, {"b.pdf": _chunks("b", "hr", "y")})
    assert report.removed == ["a.pdf"]
    assert _docs(qdrant, "hr") == [("b", "y")]


def test_last_file_of_a_domain_dropped_empties_it(qdrant: QdrantClient) -> None:
    _run(qdrant, {"a.pdf": _chunks("a", "strategy", "x")})
    _run(qdrant, {})
    assert _docs(qdrant, "strategy") == []


def test_crash_mid_run_then_domain_change_leaves_nothing_behind(qdrant: QdrantClient) -> None:
    _run(qdrant, {"a.pdf": _chunks("a", "bakery", "x")})
    with pytest.raises(Crash):  # dies after deleting stale points, before upserting
        sync(
            qdrant,
            CrashingEmbedder(),
            {"a.pdf": _chunks("a", "bakery", "changed")},
            MODEL,
            sparse=word_sparse,
        )
    _run(qdrant, {"a.pdf": _chunks("a", "strategy", "x")})
    assert (_docs(qdrant, "bakery"), _docs(qdrant, "strategy")) == ([], [("a", "x")])


def test_partially_indexed_file_is_redone(qdrant: QdrantClient) -> None:
    files = {"a.pdf": _chunks("a", "hr", "x", "y")}
    _run(qdrant, files)
    points, _ = qdrant.scroll("hr", limit=1)
    qdrant.delete("hr", points_selector=[points[0].id])
    assert _run(qdrant, files).indexed == {"a.pdf": 2}


def _vectors(q: QdrantClient, domain: str) -> set[str]:
    points, _ = q.scroll(domain, limit=1, with_vectors=True)
    vector = points[0].vector
    assert isinstance(vector, dict)
    return set(vector)


def test_points_carry_a_bm25_vector_with_sparse(qdrant: QdrantClient) -> None:
    _run(qdrant, {"a.pdf": _chunks("a", "hr", "fire exit")})
    assert _vectors(qdrant, "hr") == {DENSE, BM25}
    assert has_bm25(qdrant)


def test_dense_only_without_sparse(qdrant: QdrantClient) -> None:
    sync(qdrant, FakeEmbedder(), {"a.pdf": _chunks("a", "hr", "fire exit")}, MODEL)
    assert _vectors(qdrant, "hr") == {DENSE}
    assert not has_bm25(qdrant)


def test_switching_bm25_on_or_off_reindexes(qdrant: QdrantClient) -> None:
    files = {"a.pdf": _chunks("a", "hr", "x")}
    assert sync(qdrant, FakeEmbedder(), files, MODEL).indexed == {"a.pdf": 1}
    assert _run(qdrant, files).indexed == {"a.pdf": 1}
    assert _vectors(qdrant, "hr") == {DENSE, BM25}
    assert sync(qdrant, FakeEmbedder(), files, MODEL).indexed == {"a.pdf": 1}
    assert _vectors(qdrant, "hr") == {DENSE}


def test_collection_without_bm25_is_rebuilt(qdrant: QdrantClient) -> None:
    params = models.VectorParams(size=1024, distance=models.Distance.COSINE)
    qdrant.create_collection("hr", vectors_config={DENSE: params})
    report = _run(qdrant, {"a.pdf": _chunks("a", "hr", "x")})
    assert report.indexed == {"a.pdf": 1}
    assert BM25 in (qdrant.get_collection("hr").config.params.sparse_vectors or {})
