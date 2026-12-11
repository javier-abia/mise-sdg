"""Indexing (SPEC §5): chunks → bge-m3 dense vectors → one Qdrant collection per domain.

Idempotent. `data/index_state.json` holds one fingerprint per source file: the hash of
its chunks (text and payload), so a changed file, manifest entry or chunker all count
as a change. A file is skipped when its fingerprint is unchanged **and** Qdrant still
holds its points; a file that left the manifest has its points deleted.
"""

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args

import httpx
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from bakers.core.config import Domain
from bakers.ingest.chunk import Chunk

DOMAINS: tuple[Domain, ...] = get_args(Domain)
DENSE = "dense"
DIM = 1024  # bge-m3
INDEXED_FIELDS = ("doc_type", "product", "section", "allergens")
_NS = uuid.UUID("5d0f6f2e-7b1e-4c8e-9a51-6b4c1f0e2a10")


class FileState(BaseModel):
    domain: Domain
    doc_id: str
    fingerprint: str
    points: int


def fingerprint(chunks: Sequence[Chunk]) -> str:
    blob = json.dumps([c.model_dump() for c in chunks], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def point_id(chunk: Chunk) -> str:
    return str(uuid.uuid5(_NS, f"{chunk.doc_id}:{chunk.chunk_index}"))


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
    removed: list[str] = field(default_factory=list)


def ensure_collections(qdrant: QdrantClient) -> None:
    for name in DOMAINS:
        if qdrant.collection_exists(name):
            continue
        qdrant.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
        )
        for f in INDEXED_FIELDS:
            qdrant.create_payload_index(name, f, models.PayloadSchemaType.KEYWORD, wait=True)


def _doc_filter(doc_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    )


def _count(qdrant: QdrantClient, domain: Domain, doc_id: str) -> int:
    return qdrant.count(domain, count_filter=_doc_filter(doc_id), exact=True).count


def _delete(qdrant: QdrantClient, state: FileState) -> None:
    qdrant.delete(state.domain, points_selector=_doc_filter(state.doc_id), wait=True)


def sync(
    qdrant: QdrantClient,
    embed: Embedder,
    files: dict[str, tuple[Domain, list[Chunk]]],
    state_path: Path,
) -> Report:
    """Make Qdrant hold exactly `files` (source → domain, chunks). Returns what changed."""
    ensure_collections(qdrant)
    raw = json.loads(state_path.read_text()) if state_path.is_file() else {}
    old = {k: FileState.model_validate(v) for k, v in raw.items()}
    new: dict[str, FileState] = {}
    report = Report()

    def save() -> None:  # after every file, so a crash loses at most one file's work
        state_path.parent.mkdir(parents=True, exist_ok=True)
        merged = {**{k: v for k, v in old.items() if k not in new}, **new}
        payload = {k: v.model_dump() for k, v in sorted(merged.items())}
        state_path.write_text(json.dumps(payload, indent=2) + "\n")

    for source in sorted(set(old) - set(files)):
        _delete(qdrant, old.pop(source))
        report.removed.append(source)
        save()

    for source, (domain, chunks) in sorted(files.items()):
        doc_id = chunks[0].doc_id
        st = FileState(domain=domain, doc_id=doc_id, fingerprint=fingerprint(chunks), points=0)
        prev = old.get(source)
        # The fingerprint covers the payload, domain included. The count catches a wiped volume.
        if (
            prev
            and prev.fingerprint == st.fingerprint
            and _count(qdrant, domain, doc_id) == prev.points
        ):
            new[source] = prev
            report.skipped.append(source)
            continue
        if prev:
            _delete(qdrant, prev)
        _delete(qdrant, st)  # leftovers from a run that crashed before saving its state
        vectors = embed([c.text for c in chunks])
        qdrant.upsert(
            domain,
            points=[
                models.PointStruct(id=point_id(c), vector={DENSE: v}, payload=c.model_dump())
                for c, v in zip(chunks, vectors, strict=True)
            ],
            wait=True,
        )
        new[source] = st.model_copy(update={"points": len(chunks)})
        report.indexed[source] = len(chunks)
        save()
    old.clear()
    save()
    return report
