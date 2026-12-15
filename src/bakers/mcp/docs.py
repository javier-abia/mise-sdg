"""`search_docs` (SPEC §6): dense search per allowed collection → rerank → top 3 or not found.

1. Filters: an unknown `product` is a `ToolError` listing the valid ones (the agent sees it as
   a retry). Keyword rules fill a missing `section` when the question names a product.
2. Each collection the role allows: top `PER_COLLECTION` hits. Dense only, or with `hybrid`
   dense + BM25 prefetches fused with RRF (both under the same filters). RRF scores are
   ranks, so the pool interleaves collections by rank rather than by cosine.
3. Soft filters: with fewer than `MIN_HITS` filtered hits, hits without the quality filters
   (`section`, `doc_type`) join them, after the filtered ones. `product` stays: it names
   what the question is about. The collections never change.
4. Dedupe on (doc_id, chunk_index), cut to `RERANK_POOL`, rerank them together, keep the
   top `TOP_K`.
5. Best rerank score below `TAU` → `not_found`. Otherwise hits sorted by doc_id, so the
   prompt prefix stays stable for prefix caching.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import httpx
from fastmcp.exceptions import ToolError
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from bakers.core.config import DocType
from bakers.ingest.index import BM25, DENSE, Sparse, bm25

Embed = Callable[[Sequence[str]], list[list[float]]]
Rerank = Callable[[str, Sequence[str]], list[float]]

Section = Literal[
    "Ingredients",
    "Preparation time",
    "Utensils needed",
    "Preparation instructions",
    "Number of servings",
    "Nutritional information",
    "Allergen information",
]

PER_COLLECTION = 20
# bge-reranker-v2-m3 on 2 CPU threads takes ~0.5 s per chunk, so all ~60 candidates would
# take ~30 s. The 10 best by dense score (one embedder, so scores compare across
# collections) cost ~5 s.
RERANK_POOL = 10
TOP_K = 3
MIN_HITS = 3
# Tuned on the eval's dev split (#17, `bakers eval retrieval`): answerable questions scored
# >= -0.69 and unanswerable or out-of-role ones <= -6.34 (bge-reranker logits), so τ sits
# at the midpoint of that gap.
TAU = -3.5

# Question keyword → recipe template section. Applied only when a product is known, so a
# general question ("allergen policy") is not narrowed to recipe sections.
# Checked in order, on whole words, with the product name removed ("Donuts" is no "nuts").
SECTION_KEYWORDS: dict[str, Section] = {
    r"ingredients?": "Ingredients",
    r"allergens?|allerg(y|ies|ic)|gluten|nuts?|dairy|lactose": "Allergen information",
    r"calories|nutrition(al)?|protein|fat|sugar content": "Nutritional information",
    r"servings?|serves|portions?|how many people": "Number of servings",
    r"utensils?|equipment|tools?": "Utensils needed",
    r"how long|prep(aration)? time|minutes|hours": "Preparation time",
}


@dataclass(frozen=True)
class Options:
    """Switches on the pipeline. Production sets `hybrid` from app.yaml and keeps the rest;
    the eval turns them off one by one (the ablation, SPEC §13) and sweeps the numbers."""

    hybrid: bool = False  # dense + BM25 prefetches fused with RRF, else dense only
    rerank: bool = True  # off: the first TOP_K of the pool, never not_found
    soft_filters: bool = True  # off: filtered hits only, however few
    min_hits: int = MIN_HITS  # fewer filtered hits than this → soft filters
    tau: float = TAU  # best rerank score below this → not_found


class Hit(BaseModel):
    doc_id: str
    section: str | None
    product: str | None
    collection: str
    chunk_index: int
    score: float  # reranker relevance (logit); the first-stage score without the reranker
    text: str


class SearchResult(BaseModel):
    status: Literal["ok", "not_found"]
    hits: list[Hit]


class Reranker:
    """bge-reranker-v2-m3 on llama-server's `/v1/rerank`. Scores come back in input order."""

    def __init__(self, url: str) -> None:
        self._http = httpx.Client(base_url=url, timeout=120)

    def __call__(self, query: str, docs: Sequence[str]) -> list[float]:
        r = self._http.post("/v1/rerank", json={"query": query, "documents": list(docs)})
        r.raise_for_status()
        scores = [0.0] * len(docs)
        for item in r.json()["results"]:
            scores[item["index"]] = item["relevance_score"]
        return scores


def products(qdrant: QdrantClient, collections: Sequence[str]) -> list[str]:
    """The product names the role can see, as indexed."""
    names = {str(h.value) for c in collections for h in qdrant.facet(c, "product", limit=1000).hits}
    return sorted(names)


def resolve_product(name: str, valid: Sequence[str]) -> str:
    """Case-insensitive exact match, else a unique substring match, else a ToolError. A
    plural is tried as its singular too: the model asks for "brownies", the data says
    "Brownie"."""
    full = name.strip().casefold()
    for want in dict.fromkeys([full, full.removesuffix("s")]):
        exact = [p for p in valid if p.casefold() == want]
        partial = [p for p in valid if want and want in p.casefold()]
        if exact or len(partial) == 1:
            return (exact or partial)[0]
    raise ToolError(f"unknown product {name!r}. Valid products: {', '.join(valid)}")


def mentioned_product(query: str, valid: Sequence[str]) -> str | None:
    q = query.casefold()
    found = [p for p in valid if p.casefold() in q]
    return max(found, key=len) if found else None  # "Lemon Pie" over "Pie" if both exist


def keyword_section(query: str, product: str = "") -> Section | None:
    if product:
        query = re.sub(re.escape(product), " ", query, flags=re.IGNORECASE)
    for pattern, section in SECTION_KEYWORDS.items():
        if re.search(rf"\b({pattern})\b", query, re.IGNORECASE):
            return section
    return None


def search(
    qdrant: QdrantClient,
    embed: Embed,
    rerank: Rerank,
    collections: Sequence[str],
    query: str,
    product: str | None = None,
    section: Section | None = None,
    doc_type: DocType | None = None,
    *,
    opts: Options = Options(),
    sparse: Sparse = bm25,
) -> SearchResult:
    if not collections:
        return SearchResult(status="not_found", hits=[])
    valid = products(qdrant, collections)
    if not valid:  # e.g. hr asking for a recipe: no product to retry with, just search
        product = None
    product = resolve_product(product, valid) if product else mentioned_product(query, valid)
    if product and section is None:
        section = keyword_section(query, product)

    vector = embed([query])[0]

    def where(**filters: str | None) -> models.Filter | None:
        must = [
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in filters.items()
            if v is not None
        ]
        return models.Filter(must=list(must)) if must else None

    def candidates(flt: models.Filter | None) -> list[tuple[float, str, dict]]:
        out = []
        for c in collections:
            if opts.hybrid:
                prefetch = [
                    models.Prefetch(query=vector, using=DENSE, filter=flt, limit=PER_COLLECTION),
                    models.Prefetch(
                        query=sparse(query), using=BM25, filter=flt, limit=PER_COLLECTION
                    ),
                ]
                fused = models.FusionQuery(fusion=models.Fusion.RRF)
                points = qdrant.query_points(
                    c, prefetch=prefetch, query=fused, limit=PER_COLLECTION
                ).points
            else:
                points = qdrant.query_points(
                    c, query=vector, using=DENSE, query_filter=flt, limit=PER_COLLECTION
                ).points
            out += [(p.score, c, p.payload or {}) for p in points]
        return out

    def by_score(hits: list[tuple[float, str, dict]]) -> list[tuple[float, str, dict]]:
        return sorted(hits, key=lambda h: h[0], reverse=True)

    hits = by_score(candidates(where(product=product, section=section, doc_type=doc_type)))
    soften = opts.soft_filters and len(hits) < opts.min_hits and (section or doc_type)
    if soften:  # soft filters: same collections
        hits += by_score(candidates(where(product=product)))  # after: the pool cut keeps the first

    seen: set[tuple[str, int]] = set()
    pool = []
    for score, c, p in hits:
        key = (p["doc_id"], p["chunk_index"])
        if key not in seen:
            seen.add(key)
            pool.append((score, (c, p)))
    pool = pool[:RERANK_POOL]
    if not pool:
        return SearchResult(status="not_found", hits=[])

    if opts.rerank:
        scores = rerank(query, [p["text"] for _, (_, p) in pool])
        pool = [(s, cp) for s, (_, cp) in zip(scores, pool, strict=True)]
        ranked = sorted(pool, key=lambda x: x[0], reverse=True)[:TOP_K]
        if ranked[0][0] < opts.tau:
            return SearchResult(status="not_found", hits=[])
    else:  # no reranker: pool order (filtered hits first), first-stage scores, no τ
        ranked = pool[:TOP_K]
    kept = [
        Hit(
            doc_id=p["doc_id"],
            section=p.get("section"),
            product=p.get("product"),
            collection=c,
            chunk_index=p["chunk_index"],
            score=round(s, 4),
            text=p["text"],
        )
        for s, (c, p) in ranked
    ]
    kept.sort(key=lambda h: (h.doc_id, h.chunk_index))
    return SearchResult(status="ok", hits=kept)
