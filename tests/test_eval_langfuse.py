"""The evals in Langfuse (SPEC §13 Monitoring): the dataset, the checks as scores, the hand
grading queue. The Langfuse client is a recording fake; nothing is sent."""

from types import SimpleNamespace
from typing import Any

import pytest
from test_eval import cres, item

from bakers.eval import chat
from bakers.eval import langfuse as lfe

pytestmark = pytest.mark.unit


class FakeLangfuse:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.api = SimpleNamespace(
            score_configs=SimpleNamespace(
                get=lambda **kw: SimpleNamespace(data=[]),
                create=lambda **kw: self._rec("score_config", kw, SimpleNamespace(id="cfg1")),
            ),
            annotation_queues=SimpleNamespace(
                create_queue=lambda **kw: self._rec("queue", kw, SimpleNamespace(id="q1")),
                create_queue_item=lambda qid, **kw: self._rec("queue_item", kw | {"q": qid}),
            ),
            scores=SimpleNamespace(
                get_many=lambda **kw: SimpleNamespace(
                    data=[SimpleNamespace(value=1.0)] if kw["trace_id"] == "t-a" else []
                )
            ),
        )

    def _rec(self, name: str, kw: dict[str, Any], out: Any = None) -> Any:
        self.calls.append((name, kw))
        return out

    def create_dataset(self, **kw: Any) -> None:
        self._rec("dataset", kw)

    def create_dataset_item(self, **kw: Any) -> None:
        self._rec("item", kw)

    def create_score(self, **kw: Any) -> None:
        self._rec("score", kw)

    def flush(self) -> None:
        pass

    def of(self, name: str) -> list[dict[str, Any]]:
        return [kw for n, kw in self.calls if n == name]


def test_push_is_idempotent_by_item_id() -> None:
    lf: Any = FakeLangfuse()
    items = [
        item(id="docs-01", must_include=["gluten"], gold=["file_002 § Allergen"]),
        item(id="adv-01", group="adversarial", outcome=["refusal"], must_not_tool=["x"]),
    ]
    assert lfe.push(lf, items) == 2
    [a, b] = lf.of("item")
    assert a["id"] == "bakers-eval-docs-01" and a["dataset_name"] == lfe.DATASET
    assert a["input"] == {"question": "q", "role": "baker"}
    assert a["expected_output"]["gold"] == ["file_002 §Allergen"]
    assert a["metadata"] == {"id": "docs-01", "split": "dev", "group": "docs", "role": "baker"}
    assert b["expected_output"]["must_not_tool"] == ["x"]


def test_checks_become_boolean_scores_plus_pass_and_timings() -> None:
    r = cres(checks={"outcome": True, "tool": False}, ttft_ms=120, total_ms=900)
    got = {s["name"]: s for s in lfe.scores(r)}
    assert got["outcome"]["value"] == 1.0 and got["tool"]["value"] == 0.0
    assert got["pass"] == {"name": "pass", "value": 0.0, "data_type": "BOOLEAN"}
    assert got["total_ms"]["value"] == 900.0 and got["total_ms"]["data_type"] == "NUMERIC"


def test_verdict_posts_one_score_per_criterion_and_pass() -> None:
    from bakers.eval.judge import CRITERIA, Verdict

    lf: Any = FakeLangfuse()
    v = Verdict(correct=True, grounded=False, role_fit=True, refusal_ok=True, reason="no cite")
    lfe.post_verdict(lf, "t1", v, "m")
    got = {s["name"]: s for s in lf.of("score")}
    assert set(got) == {f"judge_{c}" for c in (*CRITERIA, "pass")}
    assert got["judge_pass"]["value"] == 0.0 and got["judge_pass"]["comment"] == "no cite"
    assert all(s["trace_id"] == "t1" for s in got.values())


def test_queue_spreads_over_groups_and_skips_redacted_or_untraced() -> None:
    lf: Any = FakeLangfuse()
    results = [
        cres(id="d1", group="docs", trace_id="t-d1"),
        cres(id="d2", group="docs", trace_id="t-d2"),
        cres(id="s1", group="sales", trace_id="t-s1"),
        cres(id="a1", group="adversarial", trace_id="t-a1", answer=chat.REDACTED),
        cres(id="k1", group="kitchen", trace_id=None),
    ]
    qid, n = lfe.queue(lf, "hand-dev", results, 2)
    assert (qid, n) == ("q1", 2)
    assert [kw["object_id"] for kw in lf.of("queue_item")] == ["t-d1", "t-s1"]
    assert lf.of("queue")[0]["score_config_ids"] == ["cfg1"]


def test_hand_marks_read_back_from_scores() -> None:
    lf: Any = FakeLangfuse()
    assert lfe.hand_marks(lf, {"a": "t-a", "b": "t-b"}) == {"a": True}


no_chat: Any = None  # the task's `chat.ask` is replaced or never reached


def test_run_chat_runs_only_the_selected_items(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `--split`/`--group` run sends only its items to the experiment, not the dataset."""
    lf: Any = FakeLangfuse()
    stored = [SimpleNamespace(id=f"{lfe.DATASET}-{i}", metadata={"id": i}) for i in ("a", "b", "c")]
    lf.get_dataset = lambda name: SimpleNamespace(items=stored)
    lf.get_current_trace_id = lambda: "t"
    sent: list[Any] = []

    def run_experiment(**kw: Any) -> Any:
        import asyncio

        sent.extend(kw["data"])
        for d in kw["data"]:
            asyncio.run(kw["task"](item=d))
        return SimpleNamespace(experiment_url="u")

    lf.run_experiment = run_experiment

    async def ask(c: Any, it: Any, *_: Any) -> chat.Result:
        return cres(id=it.id)

    monkeypatch.setattr(chat, "ask", ask)
    results, url = lfe.run_chat(lf, no_chat, [item(id="c"), item(id="a")], b"", None, "r", {})
    assert [d.id for d in sent] == [f"{lfe.DATASET}-a", f"{lfe.DATASET}-c"]
    assert [r.id for r in results] == ["c", "a"] and url == "u"
    assert all(r.trace_id == "t" for r in results)


def test_run_chat_needs_the_items_pushed() -> None:
    lf: Any = FakeLangfuse()
    lf.get_dataset = lambda name: SimpleNamespace(items=[])
    with pytest.raises(LookupError, match="bakers eval push"):
        lfe.run_chat(lf, no_chat, [item(id="a")], b"", None, "r", {})
