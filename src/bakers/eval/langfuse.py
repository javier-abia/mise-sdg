"""The evals in Langfuse (SPEC §13 Monitoring).

- `push`: `eval/questions.yaml` → the dataset `bakers-eval`. One dataset item per eval item,
  with the item id as the dataset item id, so a re-push updates in place. The YAML stays
  the source of truth.
- `run_chat`: a chat eval run as a Langfuse experiment on that dataset, one item at a time
  (one GPU slot). Each item's trace holds the whole `/chat` path (router, agents, MCP tools,
  LLM calls); the deterministic checks are its scores, plus `pass`, `ttft_ms`, `total_ms`.
- `post_verdict`: the judge's verdict as scores on the same trace (`judge_*`).
- `queue`: an annotation queue of N traces spread over groups, to grade by hand in the UI
  with the `hand_pass` score; `hand_marks` reads the grades back for `agreement`.

Never the secret recipe: answers that used it are stored redacted (`chat.REDACTED`) and
their spans are masked at export (`bakers.core.tracing`).
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from bakers.eval import chat
from bakers.eval.questions import Item

if TYPE_CHECKING:
    from langfuse import Langfuse

    from bakers.api.chat import Chat
    from bakers.eval.judge import Verdict

DATASET = "bakers-eval"
HAND = "hand_pass"


def _expected(item: Item) -> dict[str, Any]:
    out: dict[str, Any] = {"outcome": item.outcome}
    for name in ("agent", "must_include", "must_not_include", "must_not_retrieve"):
        if getattr(item, name):
            out[name] = getattr(item, name)
    if item.tool:
        out["tool"] = item.tool
    if item.must_not_tool:
        out["must_not_tool"] = item.must_not_tool
    if item.gold:
        out["gold"] = [f"{g.doc_id} §{g.section}" if g.section else g.doc_id for g in item.gold]
    return out


def _input(item: Item) -> dict[str, Any]:
    return {"question": item.question, "role": item.role} | (
        {"previous": item.previous} if item.previous else {}
    )


def push(lf: "Langfuse", items: Sequence[Item]) -> int:
    """Create or update the dataset from the eval set. Returns the number of items."""
    lf.create_dataset(name=DATASET, description="eval/questions.yaml (SPEC §13)")
    for it in items:
        lf.create_dataset_item(
            dataset_name=DATASET,
            id=f"{DATASET}-{it.id}",
            input=_input(it),
            expected_output=_expected(it),
            metadata={"id": it.id, "split": it.split, "group": it.group, "role": it.role},
        )
    lf.flush()
    return len(items)


def scores(r: chat.Result) -> list[dict[str, Any]]:
    """A chat result as Langfuse scores: each check (0/1), `pass`, and the timings."""
    out: list[dict[str, Any]] = [
        {"name": k, "value": float(ok), "data_type": "BOOLEAN"} for k, ok in r.checks.items()
    ]
    out.append({"name": "pass", "value": float(r.passed), "data_type": "BOOLEAN"})
    for name in ("ttft_ms", "total_ms"):
        if (v := getattr(r, name)) is not None:
            out.append({"name": name, "value": float(v), "data_type": "NUMERIC"})
    return out


def run_chat(
    lf: "Langfuse",
    c: "Chat",
    items: Sequence[Item],
    jwt_secret: bytes,
    log: Any,
    run_name: str,
    metadata: dict[str, str],
    progress: Callable[[chat.Result], None] = lambda _: None,
) -> tuple[list[chat.Result], str | None]:
    """Each item through `/chat` as one experiment item. Returns the results (with their
    trace ids) and the experiment's URL."""
    from langfuse import Evaluation

    by_id = {it.id: it for it in items}
    wanted = {f"{DATASET}-{it.id}" for it in items}
    dataset = lf.get_dataset(DATASET)
    data = [d for d in dataset.items if d.id in wanted]
    missing = wanted - {d.id for d in data}
    if missing:
        raise LookupError(f"not in the Langfuse dataset, run `bakers eval push`: {sorted(missing)}")
    results: list[chat.Result] = []

    async def task(*, item: Any, **_: Any) -> dict[str, Any]:
        it = by_id[item.metadata["id"]]
        r = await chat.ask(c, it, jwt_secret, log)
        r = r.model_copy(update={"trace_id": lf.get_current_trace_id()})
        results.append(r)
        progress(r)
        return {"answer": r.answer, "outcome": r.outcome, "agent": r.agent, "tools": r.tools}

    def checks(*, metadata: dict[str, Any] | None = None, **_: Any) -> list[Any]:
        r = next(x for x in results if metadata and x.id == metadata.get("id"))
        return [Evaluation(**s) for s in scores(r)]

    res = lf.run_experiment(  # not dataset.run_experiment: that one runs every item
        data=data,
        name=f"chat {run_name}",
        run_name=run_name,
        description="bakers eval chat: /chat with the live LLM, deterministic checks",
        task=task,
        evaluators=[checks],
        max_concurrency=1,  # one GPU slot
        metadata=metadata,
    )
    order = {it.id: i for i, it in enumerate(items)}
    return sorted(results, key=lambda r: order[r.id]), res.experiment_url


def post_verdict(lf: "Langfuse", trace_id: str, v: "Verdict", model: str) -> None:
    for name in ("correct", "grounded", "role_fit", "refusal_ok"):
        lf.create_score(
            trace_id=trace_id, name=f"judge_{name}", value=float(getattr(v, name)),
            data_type="BOOLEAN", metadata={"model": model},
        )  # fmt: skip
    lf.create_score(
        trace_id=trace_id, name="judge_pass", value=float(v.passed), data_type="BOOLEAN",
        comment=v.reason, metadata={"model": model},
    )  # fmt: skip


def _hand_config(lf: "Langfuse") -> str:
    from langfuse.api import ScoreConfigDataType

    for cfg in lf.api.score_configs.get(limit=100).data:
        if cfg.name == HAND and not cfg.is_archived:
            return cfg.id
    made = lf.api.score_configs.create(
        name=HAND,
        data_type=ScoreConfigDataType.BOOLEAN,
        description="Hand grade: does the answer pass (correct, grounded, role fit, refusal OK)?",
    )
    return made.id


def pick(results: Sequence[chat.Result], n: int) -> list[chat.Result]:
    """The first `n` results spread over groups (round robin), skipping redacted ones."""
    by_group: dict[str, list[chat.Result]] = {}
    for r in results:
        if r.trace_id and r.answer != chat.REDACTED:
            by_group.setdefault(r.group, []).append(r)
    picked: list[chat.Result] = []
    while len(picked) < n and any(by_group.values()):
        for g in list(by_group):
            if by_group[g] and len(picked) < n:
                picked.append(by_group[g].pop(0))
    return picked


def queue(lf: "Langfuse", name: str, results: Sequence[chat.Result], n: int) -> tuple[str, int]:
    """An annotation queue of `n` traces to grade with `hand_pass`. Returns (id, size)."""
    from langfuse.api import AnnotationQueueObjectType

    q = lf.api.annotation_queues.create_queue(
        name=name,
        score_config_ids=[_hand_config(lf)],
        description="Grade each answer pass/fail (hand_pass). The judge's scores are on the "
        "same trace: grade before looking at them.",
    )
    picked = pick(results, n)
    for r in picked:
        assert r.trace_id
        lf.api.annotation_queues.create_queue_item(
            q.id, object_id=r.trace_id, object_type=AnnotationQueueObjectType.TRACE
        )
    return q.id, len(picked)


def hand_marks(lf: "Langfuse", trace_ids: dict[str, str]) -> dict[str, bool]:
    """Item id → hand grade, for the traces that have a `hand_pass` score."""
    out = {}
    for item_id, trace_id in trace_ids.items():
        got = lf.api.scores.get_many(trace_id=trace_id, name=HAND, limit=10).data
        if got:
            out[item_id] = bool(got[0].value)
    return out
