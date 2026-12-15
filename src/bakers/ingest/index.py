"""Indexing (SPEC §5): chunks → bge-m3 dense vectors → one Qdrant collection per domain.
With `sparse` (`flags.hybrid`), each point also gets a BM25 vector, which Qdrant computes
itself (`qdrant/bm25`, IDF modifier) from the same text. Off by default: the ablation (§13)
found BM25 doesn't help, so ingest doesn't pay for it.

Idempotent, with Qdrant as the only owner of index state. Every point carries its file's
`index_hash` (the hash of the file's chunks, the embedding model and whether BM25 is on, so
flipping `flags.hybrid` reindexes everything). Each run:

1. In every collection, delete points whose `index_hash` isn't wanted there. That covers
   a changed file, a file moved to another domain, and a file no longer approved,
   whatever happened before (crash, wiped volume).
2. Embed and upsert each file whose points aren't all there. Unchanged files are skipped.

Collections always declare the `bm25` sparse vector, used or not, so turning hybrid on needs
no schema change. One made before that schema is dropped and recreated: Qdrant can't add a
sparse vector in place, and the index is derived state anyway.
"""

import hashlib
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import get_args

import httpx
from qdrant_client import QdrantClient, models

from bakers.core.config import Domain
from bakers.ingest.chunk import Chunk

DOMAINS: tuple[Domain, ...] = get_args(Domain)
DENSE = "dense"
BM25 = "bm25"
DIM = 1024  # bge-m3
INDEXED_FIELDS = (
    *("doc_type", "product", "section", "allergens", "may_contain"),  # search filters
    *("source", "index_hash"),  # sync
)
_NS = uuid.UUID("5d0f6f2e-7b1e-4c8e-9a51-6b4c1f0e2a10")


# Text → the sparse vector Qdrant stores and queries. In production Qdrant tokenises and
# weights the text itself; tests pass precomputed `SparseVector`s (no inference in memory).
Sparse = Callable[[str], models.Document | models.SparseVector]


def bm25(text: str) -> models.Document:
    return models.Document(text=text, model="qdrant/bm25")


def has_bm25(qdrant: QdrantClient) -> bool:
    """Whether the index holds BM25 vectors (an ingest ran with `flags.hybrid` on)."""
    has = models.Filter(must=[models.HasVectorCondition(has_vector=BM25)])
    return any(
        qdrant.collection_exists(c) and qdrant.count(c, count_filter=has, exact=True).count
        for c in DOMAINS
    )


def index_hash(chunks: Sequence[Chunk], model: str) -> str:
    blob = json.dumps([model, *(c.model_dump() for c in chunks)], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class Embedder:
    """bge-m3 on llama-server's OpenAI-compatible endpoint. Vectors come back normalised."""

    def __init__(self, url: str, batch: int = 16) -> None:
        self._http = httpx.Client(base_url=url, timeout=300)
        self._batch = batch

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            r = self._http.post("/v1/embeddings", json={"input": list(texts[i : i + self._batch])})
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return out


@dataclass
class Report:
    indexed: dict[str, int] = field(default_factory=dict)  # source → points written
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)  # sources with no points left


def _current(qdrant: QdrantClient, name: str) -> bool:
    sparse = qdrant.get_collection(name).config.params.sparse_vectors or {}
    return BM25 in sparse


def ensure_collections(qdrant: QdrantClient) -> None:
    for name in DOMAINS:
        if qdrant.collection_exists(name) and not _current(qdrant, name):
            qdrant.delete_collection(name)  # older schema: rebuilt by this run
        if not qdrant.collection_exists(name):
            params = models.VectorParams(size=DIM, distance=models.Distance.COSINE)
            qdrant.create_collection(
                name,
                vectors_config={DENSE: params},
                sparse_vectors_config={
                    BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        for f in INDEXED_FIELDS:  # every run: a no-op when present, repairs a partial create
            qdrant.create_payload_index(name, f, models.PayloadSchemaType.KEYWORD, wait=True)


def _facet(qdrant: QdrantClient, collection: str, key: str) -> dict[str, int]:
    hits = qdrant.facet(collection, key, limit=100_000, exact=True).hits
    return {str(h.value): h.count for h in hits}


def sync(
    qdrant: QdrantClient,
    embed: Embedder,
    files: dict[str, tuple[Domain, list[Chunk]]],
    model: str,
    sparse: Sparse | None = None,
) -> Report:
    """Make Qdrant hold exactly `files` (source → domain, chunks). Returns what changed.
    `sparse` adds a BM25 vector to each point (hybrid search); `None` is dense only."""
    ensure_collections(qdrant)
    report = Report()
    key = f"{model}:{DENSE}+{BM25}" if sparse else f"{model}:{DENSE}"  # the vectors written
    want = {s: (d, cs, index_hash(cs, key)) for s, (d, cs) in files.items()}
    before: set[str] = set()

    # Delete first, everywhere: a stale chunk must never outlive its approval.
    for coll in DOMAINS:
        before |= set(_facet(qdrant, coll, "source"))
        keep = [h for d, _, h in want.values() if d == coll]
        stale = models.Filter(
            must_not=[models.FieldCondition(key="index_hash", match=models.MatchAny(any=keep))]
        )
        qdrant.delete(coll, points_selector=stale if keep else models.Filter(), wait=True)
    report.removed = sorted(before - set(files))

    for source, (domain, chunks, h) in sorted(want.items()):
        if _facet(qdrant, domain, "index_hash").get(h) == len(chunks):
            report.skipped.append(source)
            continue
        vectors = embed([c.text for c in chunks])
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_NS, f"{source}:{c.chunk_index}")),
                vector={DENSE: v, BM25: sparse(c.text)} if sparse else {DENSE: v},
                payload=c.model_dump() | {"index_hash": h},
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        qdrant.upsert(domain, points=points, wait=True)
        report.indexed[source] = len(chunks)
    return report
