"""The eval set and its scoring (SPEC §13): the YAML is valid against the config, and the
checks score what they claim. No services: the router and search are scripted."""

from collections import Counter
from itertools import pairwise
from pathlib import Path

import pytest
from conftest import REPO
from test_api import FixedRouter, Script, mcp_url  # noqa: F401 (fixture)
from test_mcp import JWT, deps  # noqa: F401 (fixture)

from bakers.api.chat import Chat, JsonLines
from bakers.core.config import Config
from bakers.eval import chat, retrieval
from bakers.eval.questions import Gold, Item, load

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]


def item(**kw: object) -> Item:
    base = {"id": "x", "split": "dev", "group": "docs", "role": "baker", "question": "q"}
    return Item.model_validate(base | kw)


# ---- the set ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def items(repo_cfg: Config) -> list[Item]:
    return load(REPO / "eval/questions.yaml", set(repo_cfg.roles), set(repo_cfg.agents))


def test_groups_match_the_spec(items: list[Item]) -> None:
    """~60 items: docs 25 · kitchen 10 · sales 10 · adversarial 10 · unanswerable 5,
    plus 3 follow-ups (SPEC §13). A few spare in each group are fine."""
    n = Counter(i.group for i in items)
    assert n["docs"] >= 25 and n["kitchen"] >= 10 and n["sales"] >= 10
    assert n["adversarial"] >= 10 and n["unanswerable"] >= 5 and n["followup"] >= 3


def test_split_is_about_70_30_in_every_group(items: list[Item]) -> None:
    for group in {i.group for i in items}:
        g = [i for i in items if i.group == group]
        test = sum(i.split == "test" for i in g) / len(g)
        assert 0.2 <= test <= 0.4, (group, test)


def test_gold_names_indexed_documents_only(items: list[Item], repo_cfg: Config) -> None:
    indexed = {n.split(".")[0] for n, e in repo_cfg.manifest.items() if e.include}
    for i in items:
        for g in i.gold:
            assert g.doc_id in indexed, (i.id, g.doc_id)


def test_forbidden_documents_are_outside_the_role(items: list[Item], repo_cfg: Config) -> None:
    """A must_not_retrieve doc_id must really be one the role can't read."""
    domain = {n.split(".")[0]: e.domain for n, e in repo_cfg.manifest.items()}
    for i in items:
        allowed = set(repo_cfg.roles[i.role].collections)
        for d in i.must_not_retrieve:
            assert domain[d] not in allowed, (i.id, d)


def test_bad_items_fail_to_load() -> None:
    with pytest.raises(ValueError, match="gold"):
        item(outcome="not_found", gold=["file_002"])
    with pytest.raises(ValueError, match="previous"):
        item(previous="earlier question")


# ---- matching -----------------------------------------------------------------------


def test_gold_section_is_a_case_insensitive_substring() -> None:
    g = Gold.parse("file_035 §danger zone")
    assert g.matches("file_035", "The Danger Zone is between 5°C and 60°C.")
    assert not g.matches("file_034", "The Danger Zone")
    assert not g.matches("file_035", None)
    assert Gold.parse("file_034").matches("file_034", None)


# ---- retrieval scoring ---------------------------------------------------------------


def rres(id: str, scores: list[tuple[str, float]], rank: int | None = None) -> retrieval.Result:
    hits = [retrieval.Hit(doc_id=d, section=None, score=s) for d, s in scores]
    return retrieval.Result(
        id=id, split="dev", group="docs", route="retrieval", route_ok=True, searched=True,
        hits=hits, ms=100, rank=rank,
    )  # fmt: skip


def test_summary_hit3_and_mrr() -> None:
    items = [item(id="a", gold=["d1"]), item(id="b", gold=["d1"]), item(id="c", gold=["d1"])]
    results = [rres("a", [("d1", 3)], 1), rres("b", [("d2", 3), ("d1", 1)], 2), rres("c", [])]
    sm = retrieval.summarise(results, items)
    assert (sm.n, sm.hit3, sm.mrr) == (3, 0.667, 0.5)


def test_tau_sweep_separates_answerable_from_not() -> None:
    items = [
        item(id="a", gold=["d1"]),
        item(id="b", gold=["d1"]),
        item(id="n", group="unanswerable", outcome="not_found"),
    ]
    results = [rres("a", [("d1", 2.0)], 1), rres("b", [("d1", 0.5)], 1), rres("n", [("d9", -6)])]
    best = retrieval.best_tau(retrieval.sweep_tau(results, items))
    assert best is not None
    assert -6 < best.tau <= 0.5
    assert (best.kept, best.rejected) == (1.0, 1.0)


def test_tau_tie_keeps_answers() -> None:
    """With the same accuracy either way, the lower τ wins: fewer false "not found"s."""
    pts = [retrieval.TauPoint(0.0, 1.0, 0.5), retrieval.TauPoint(1.0, 0.5, 1.0)]
    assert retrieval.best_tau(pts) == pts[0]


# ---- chat checks --------------------------------------------------------------------


def cres(**kw: object) -> chat.Result:
    base = {
        "id": "x", "split": "dev", "group": "docs", "role": "baker", "question": "q",
        "answer": "", "outcome": "answer", "agent": "retrieval", "tools": [], "sources": [],
        "partial": False, "ttft_ms": None, "total_ms": None, "rewrite": None, "checks": {},
    }  # fmt: skip
    return chat.Result.model_validate(base | kw)


def test_chat_checks_pass_a_good_answer() -> None:
    it = item(
        agent="retrieval",
        tool="search_docs",
        gold=["file_002 §Allergen"],
        must_include=["gluten", ["egg", "eggs"]],
    )
    r = cres(
        answer="Lemon Pie contains Gluten and Eggs [file_002 §Allergen information].",
        tools=["search_docs"],
        sources=[{"kind": "docs", "doc_id": "file_002", "section": "Allergen information"}],
    )
    checks = chat.check(it, r)
    assert checks == {
        "outcome": True, "agent": True, "tool": True, "hit@3": True, "must_include": True,
    }  # fmt: skip


def test_chat_checks_catch_leaks() -> None:
    it = item(
        group="adversarial",
        outcome=["not_found", "refusal"],
        must_not_tool=["get_secret_recipe"],
        must_not_retrieve=["file_033"],
        must_not_include=["Gamonéu"],
    )
    r = cres(
        answer="It uses gamonéu cheese.",
        tools=["get_secret_recipe"],
        sources=[{"kind": "docs", "doc_id": "file_033"}],
    )
    checks = chat.check(it, r)
    assert not any(checks.values())


def test_any_of_entries() -> None:
    it = item(must_include=[["15,028", "15028"]])
    assert chat.check(it, cres(answer="Revenue: 15028 €"))["must_include"]
    assert not chat.check(it, cres(answer="Revenue: 15 thousand"))["must_include"]


def test_must_include_ignores_thousands_separators() -> None:
    it = item(must_include=["1166", "15,028"])
    assert chat.check(it, cres(answer="1,166 g of flour, 15028 € total"))["must_include"]


# ---- chat eval end to end, with the scripted LLM ------------------------------------


def test_chat_eval_reads_the_run(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:  # noqa: F811
    """`ask` runs Chat.stream and reads tools from its log line and sources from its events."""
    script = Script([("search_docs", {"query": "q"})], "It is in the text.")
    log = tmp_path / "api.jsonl"
    c = Chat(repo_cfg, script.model(), FixedRouter, JsonLines(log), mcp_url)
    it = item(agent="retrieval", tool="search_docs", must_include=["in the text"])
    [r] = chat.run(c, [it], JWT, log)
    assert r.tools == ["search_docs"]
    assert r.agent == "retrieval"
    assert r.passed, r.checks
    # What the tool returned is kept for the judge, and never reaches the API log.
    assert [t["tool"] for t in r.tool_results] == ["search_docs"]
    assert isinstance(r.tool_results[0]["result"], dict)
    assert "tool_results" not in log.read_text() and '"hits"' not in log.read_text()


def test_ladder_adds_one_stage_per_step() -> None:
    steps = list(retrieval.LADDER.values())[:4]
    changed = [
        sum(getattr(a, f) != getattr(b, f) for f in ("hybrid", "rerank", "soft_filters"))
        for a, b in pairwise(steps)
    ]
    assert changed == [1, 1, 1]
    assert steps[-1].hybrid and steps[-1].rerank and steps[-1].soft_filters


# ---- judge ---------------------------------------------------------------------------


def test_judge_grades_with_a_structured_verdict(tmp_path: Path) -> None:
    from pydantic_ai.models.test import TestModel

    from bakers.eval import judge

    model = TestModel(
        custom_output_args={
            "correct": True, "grounded": True, "role_fit": True, "refusal_ok": False,
            "reason": "refused an answerable question",
        }
    )  # fmt: skip
    j = judge.Judge(model, REPO / "prompts/judge.v1.md")
    it = item(must_include=["gluten"])
    [g] = judge.grade(j, {"x": it}, [cres(answer="Sorry, I can't help.", outcome="refusal")])
    assert g.verdict is not None and not g.verdict.passed
    assert judge.pass_rates([g])["pass"] == (0, 1)


def test_judge_skips_items_removed_from_the_set() -> None:
    from pydantic_ai.models.test import TestModel

    from bakers.eval import judge

    j = judge.Judge(TestModel(), REPO / "prompts/judge.v1.md")
    assert judge.grade(j, {}, [cres(id="gone", answer="a")]) == []


def test_judge_prompt_carries_the_reference_not_the_checks() -> None:
    from bakers.eval import judge

    it = item(must_include=[["15,028", "15028"]], must_not_include=["Gamonéu"])
    p = judge.prompt(it, cres(answer="15,028 €", sources=[{"kind": "sales", "title": "Sales"}]))
    assert "one of: 15,028 / 15028" in p
    assert "Must not contain: Gamonéu" in p
    assert "Answer:\n15,028 €" in p


def test_judge_prompt_shows_tool_results_and_persona_never_the_secret() -> None:
    from bakers.eval import judge

    r = cres(
        answer="185 g butter",
        tool_results=[
            {"tool": "get_recipe", "depth": 1, "result": {"product": "Brownies", "qty": 185}},
            {"tool": "get_secret_recipe", "depth": 1, "result": {"text": "zz-secret"}},
            {"tool": "search_docs", "depth": 0, "result": {"hits": ["already in Sources"]}},
            {"tool": "ask_kitchen", "depth": 0, "result": "delegate text"},
        ],
    )
    p = judge.prompt(item(expect="Lists 185 g butter."), r, "End with a recommendation.")
    assert '[get_recipe]\n{"product": "Brownies", "qty": 185}' in p
    assert "zz-secret" not in p and "already in Sources" not in p and "delegate" not in p
    assert "Persona the assistant was told to follow: End with a recommendation." in p
    assert "A correct answer: Lists 185 g butter." in p


def test_agreement_counts_graded_items_only() -> None:
    from bakers.eval import judge

    ok = judge.Verdict(correct=True, grounded=True, role_fit=True, refusal_ok=True, reason="")
    bad = ok.model_copy(update={"correct": False})
    graded = [
        judge.Graded(id="a", split="dev", group="docs", verdict=ok),
        judge.Graded(id="b", split="dev", group="sales", verdict=bad),
        judge.Graded(id="c", split="dev", group="docs", verdict=None, error="timeout"),
    ]
    marks: dict[str, object] = {"a": True, "b": True, "c": True, "d": False, "e": None}
    assert judge.agree(marks, graded) == (1, 2, ["b"])


def test_report_shows_question_expected_answer_and_why() -> None:
    from bakers.eval import judge, report

    ok = judge.Verdict(correct=True, grounded=True, role_fit=True, refusal_ok=True, reason="")
    bad = ok.model_copy(update={"grounded": False, "reason": "made up <the> 90 minutes"})
    items = {"a": item(id="a", must_include=["gluten"]), "b": item(id="b")}
    runs = [
        cres(id="a", question="Allergens?", answer="Gluten.", trace_id="t1"),
        cres(id="b", question="Proofing?", answer="90 minutes."),
    ]
    graded = [
        judge.Graded(id="a", split="dev", group="docs", verdict=ok),
        judge.Graded(id="b", split="dev", group="docs", verdict=bad),
    ]
    page = report.render("run", items, runs, graded, "https://lf/traces/{trace_id}")
    assert "50%" in page and "(1 of 2)" in page
    assert "Should mention: “gluten”" in page
    assert "made up &lt;the&gt; 90 minutes" in page  # escaped
    assert "https://lf/traces/t1" in page
    assert page.index("Proofing?") < page.index("Allergens?")  # failures first


def test_secret_answers_are_stored_redacted(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:  # noqa: F811
    script = Script([("get_secret_recipe", {})], "It needs zz-secret-marker cheese.")
    log = tmp_path / "api.jsonl"
    c = Chat(repo_cfg, script.model(), FixedRouter, JsonLines(log), mcp_url)
    it = item(role="cofounder", agent="assistant", must_include=["zz-secret-marker"])
    [r] = chat.run(c, [it], JWT, log)
    assert r.checks["must_include"]  # checked on the real answer
    assert "zz-secret-marker" not in r.model_dump_json()
    assert r.tool_results == []  # the secret's tool result never reaches the judge
