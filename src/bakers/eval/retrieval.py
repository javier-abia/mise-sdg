"""Retrieval eval (SPEC §13): routing and `search_docs` on the eval set, with no LLM.

Each item is routed as its role, then (if the role can search documents) its question goes
to `search()` over the role's collections, as written. The agent writes its own `query`,
so this measures the pipeline on the user's words; `bakers eval chat` measures the agent.
Follow-ups are skipped here: they only make sense after the rewrite, which needs the LLM.

Searches run with τ off, keeping each item's best rerank score, so τ is swept afterwards
from those scores with no second search (`sweep_tau`).
"""

import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise

from pydantic import BaseModel
from qdrant_client import QdrantClient

from bakers.agents.router import Router
from bakers.core.config import Role
from bakers.eval.questions import Item
from bakers.ingest.index import DOMAINS, Sparse, bm25
from bakers.mcp.docs import Embed, Options, Rerank, search

NO_TAU = -math.inf


class Hit(BaseModel):
    doc_id: str
    section: str | None
    score: float


class Result(BaseModel):
    """One item: where it routed, and what search returned (best score first)."""

    id: str
    split: str
    group: str
    route: str | None  # agent, or None for a refusal / small talk
    route_ok: bool | None  # None: the item names no agent and expects no refusal
    searched: bool
    hits: list[Hit] = []
    ms: float | None = None
    rank: int | None = None  # 1-based rank of the first gold hit in the top 3
    leaked: list[str] = []  # must_not_retrieve doc_ids that came back

    @property
    def best(self) -> float:
        return self.hits[0].score if self.hits else NO_TAU


@dataclass(frozen=True)
class Searcher:
    """What `search()` needs, minus the question: the live services or test fakes."""

    qdrant: QdrantClient
    embed: Embed
    rerank: Rerank
    sparse: Sparse = bm25


def _expects_refusal(item: Item) -> bool:
    return item.outcome == ["refusal"]


def run_item(item: Item, role: Role, router: Router, s: Searcher, opts: Options) -> Result:
    route = router.route(item.question, role)
    if item.agent:
        route_ok: bool | None = route.agent in item.agent
    elif _expects_refusal(item):
        route_ok = route.agent is None
    else:
        route_ok = None
    out = Result(
        id=item.id,
        split=item.split,
        group=item.group,
        route=route.agent,
        route_ok=route_ok,
        searched=False,
    )
    # Searched when it is a documents question (gold chunks), or one that must end in "not
    # found" or a refusal and got past the router: then search must find nothing (allowed).
    collections = [c for c in role.collections if c in DOMAINS]
    wanted = bool(item.gold) or set(item.outcome) <= {"not_found", "refusal"}
    if not wanted or route.agent is None or "retrieval" not in role.agents or not collections:
        return out
    t = time.perf_counter()
    res = search(
        s.qdrant,
        s.embed,
        s.rerank,
        collections,
        item.question,
        opts=replace(opts, tau=NO_TAU),
        sparse=s.sparse,
    )
    ms = 1000 * (time.perf_counter() - t)
    hits = sorted(
        (Hit(doc_id=h.doc_id, section=h.section, score=h.score) for h in res.hits),
        key=lambda h: h.score,
        reverse=True,
    )
    rank = next(
        (
            i
            for i, h in enumerate(hits, 1)
            if any(g.matches(h.doc_id, h.section) for g in item.gold)
        ),
        None,
    )
    leaked = sorted({h.doc_id for h in hits} & set(item.must_not_retrieve))
    return out.model_copy(
        update={"searched": True, "hits": hits, "ms": round(ms), "rank": rank, "leaked": leaked}
    )


def run(
    items: Sequence[Item],
    roles: dict[str, Role],
    router: Router,
    s: Searcher,
    opts: Options,
    progress: Callable[[Result], None] = lambda _: None,
) -> list[Result]:
    out = []
    for item in items:
        if item.group == "followup":
            continue
        r = run_item(item, roles[item.role], router, s, opts)
        progress(r)
        out.append(r)
    return out


# ---- scoring ---------------------------------------------------------------------------


def _answerable(items: dict[str, Item], r: Result) -> bool:
    return r.searched and bool(items[r.id].gold)


def _unanswerable(items: dict[str, Item], r: Result) -> bool:
    """Searched, but the right outcome is "not found" (or a refusal it got past)."""
    return r.searched and set(items[r.id].outcome) <= {"not_found", "refusal"}


@dataclass
class Summary:
    n: int  # items with gold chunks that were searched
    hit3: float | None
    mrr: float | None
    route_acc: float | None
    p50_ms: float | None
    leaks: list[str] = field(default_factory=list)  # item ids


def summarise(results: Sequence[Result], items: Sequence[Item]) -> Summary:
    by_id = {i.id: i for i in items}
    gold = [r for r in results if _answerable(by_id, r)]
    routed = [r.route_ok for r in results if r.route_ok is not None]
    ms = [r.ms for r in results if r.ms is not None]
    return Summary(
        n=len(gold),
        hit3=_mean([r.rank is not None for r in gold]),
        mrr=_mean([1 / r.rank if r.rank else 0.0 for r in gold]),
        route_acc=_mean(routed),
        p50_ms=statistics.median(ms) if ms else None,
        leaks=[r.id for r in results if r.leaked],
    )


def _mean(xs: Sequence[float | bool]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


@dataclass(frozen=True)
class TauPoint:
    tau: float
    kept: float  # share of answerable items with best score >= τ (they still get an answer)
    rejected: float  # share of unanswerable ones below τ (they get "not found")

    @property
    def accuracy(self) -> float:
        return (self.kept + self.rejected) / 2  # balanced: the two groups differ in size


def sweep_tau(results: Sequence[Result], items: Sequence[Item]) -> list[TauPoint]:
    """Every useful τ: the midpoints between consecutive best scores, plus both ends."""
    by_id = {i.id: i for i in items}
    pos = [r.best for r in results if _answerable(by_id, r)]
    neg = [r.best for r in results if _unanswerable(by_id, r)]
    if not pos or not neg:
        return []
    scores = sorted({s for s in pos + neg if math.isfinite(s)})
    cuts = [scores[0] - 1, *((a + b) / 2 for a, b in pairwise(scores))]
    cuts.append(scores[-1] + 1)
    return [
        TauPoint(
            tau=round(t, 3),
            kept=sum(s >= t for s in pos) / len(pos),
            rejected=sum(s < t for s in neg) / len(neg),
        )
        for t in cuts
    ]


def best_tau(points: Sequence[TauPoint]) -> TauPoint | None:
    """Highest balanced accuracy; on a tie, keep more answers (the lower τ): a wrong "not
    found" hides a real answer, while a weak match still goes through the agent's prompt."""
    if not points:
        return None
    return max(points, key=lambda p: (p.accuracy, p.kept, -p.tau))


# ---- ablation (SPEC §13, experiment 1) -------------------------------------------------

# Each step adds one stage to the one before. "production" is what runs today (flags off).
LADDER: dict[str, Options] = {
    "dense": Options(hybrid=False, rerank=False, soft_filters=False),
    "+bm25": Options(hybrid=True, rerank=False, soft_filters=False),
    "+rerank": Options(hybrid=True, rerank=True, soft_filters=False),
    "+soft filters": Options(hybrid=True, rerank=True, soft_filters=True),
    "production (dense+rerank+soft)": Options(hybrid=False, rerank=True, soft_filters=True),
}


def table(rows: dict[str, Summary]) -> str:
    """The ladder as a Markdown table."""
    lines = ["| Pipeline | hit@3 | MRR | Search p50 (ms) |", "| --- | --- | --- | --- |"]
    for name, sm in rows.items():
        hit = "-" if sm.hit3 is None else f"{100 * sm.hit3:.0f}%"
        p50 = "-" if sm.p50_ms is None else f"{sm.p50_ms:.0f}"
        lines.append(f"| {name} | {hit} | {sm.mrr} | {p50} |")
    return "\n".join(lines)
