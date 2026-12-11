from collections.abc import Sequence
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from bakers.core.config import Domain
from bakers.ingest.chunk import Chunk
from bakers.ingest.index import DOMAINS, Embedder, sync

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]


class FakeEmbedder(Embedder):
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0] + [0.0] * 1023 for _ in texts]


def _chunks(doc_id: str, domain: Domain, *texts: str) -> tuple[Domain, list[Chunk]]:
    return domain, [
        Chunk(doc_id=doc_id, source="s", domain=domain, doc_type="policy", chunk_index=i, text=t)
        for i, t in enumerate(texts)
    ]


@pytest.fixture
def qdrant() -> QdrantClient:
    return QdrantClient(":memory:")


def _docs(q: QdrantClient, domain: str) -> list[tuple[str, str]]:
    points, _ = q.scroll(domain, limit=100)
    return sorted((p.payload["doc_id"], p.payload["text"]) for p in points if p.payload)


def test_one_collection_per_domain(qdrant: QdrantClient, tmp_path: Path) -> None:
    sync(qdrant, FakeEmbedder(), {"a.pdf": _chunks("a", "hr", "x")}, tmp_path / "s.json")
    assert {c.name for c in qdrant.get_collections().collections} == set(DOMAINS)
    assert _docs(qdrant, "hr") == [("a", "x")]
    assert _docs(qdrant, "bakery") == []


def test_second_run_does_nothing(qdrant: QdrantClient, tmp_path: Path) -> None:
    files = {"a.pdf": _chunks("a", "hr", "x", "y"), "b.pdf": _chunks("b", "bakery", "z")}
    embed = FakeEmbedder()
    first = sync(qdrant, embed, files, tmp_path / "s.json")
    second = sync(qdrant, embed, files, tmp_path / "s.json")
    assert first.indexed == {"a.pdf": 2, "b.pdf": 1}
    assert (second.indexed, sorted(second.skipped)) == ({}, ["a.pdf", "b.pdf"])
    assert embed.calls == 2


def test_changed_file_replaces_its_points(qdrant: QdrantClient, tmp_path: Path) -> None:
    state = tmp_path / "s.json"
    sync(qdrant, FakeEmbedder(), {"a.pdf": _chunks("a", "hr", "x", "y")}, state)
    report = sync(qdrant, FakeEmbedder(), {"a.pdf": _chunks("a", "hr", "new")}, state)
    assert report.indexed == {"a.pdf": 1}
    assert _docs(qdrant, "hr") == [("a", "new")]


def test_file_moved_to_another_domain_leaves_the_old_one(
    qdrant: QdrantClient, tmp_path: Path
) -> None:
    state = tmp_path / "s.json"
    sync(qdrant, FakeEmbedder(), {"a.pdf": _chunks("a", "bakery", "x")}, state)
    sync(qdrant, FakeEmbedder(), {"a.pdf": _chunks("a", "strategy", "x")}, state)
    assert (_docs(qdrant, "bakery"), _docs(qdrant, "strategy")) == ([], [("a", "x")])


def test_file_dropped_from_the_manifest_is_deleted(qdrant: QdrantClient, tmp_path: Path) -> None:
    state = tmp_path / "s.json"
    sync(qdrant, FakeEmbedder(), {"a.pdf": _chunks("a", "hr", "x")}, state)
    report = sync(qdrant, FakeEmbedder(), {}, state)
    assert report.removed == ["a.pdf"]
    assert _docs(qdrant, "hr") == []


def test_lost_qdrant_data_is_reindexed(qdrant: QdrantClient, tmp_path: Path) -> None:
    state = tmp_path / "s.json"
    files = {"a.pdf": _chunks("a", "hr", "x")}
    sync(qdrant, FakeEmbedder(), files, state)
    fresh = QdrantClient(":memory:")  # e.g. the volume was wiped, data/ was not
    assert sync(fresh, FakeEmbedder(), files, state).indexed == {"a.pdf": 1}
