"""Ingestion agent (SPEC §5, ROL-09): read-only tools, the merge with the rules, and the
rules-vs-agent scoring. The model is scripted; no LLM."""

import asyncio
from pathlib import Path

import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.models.test import TestModel

from bakers.core.config import Config, ManifestEntry
from bakers.eval.labelling import score
from bakers.ingest import agent as ia
from bakers.ingest.parse import Parsed

pytestmark = pytest.mark.unit

RECIPE = """# Piston Cake
## Ingredients
- 2 pistons
- 1 litre motor oil
## Preparation time
- 10 minutes
"""
POLICY = """# Vacation Policy
## 1. Entitlement
Employees get 30 days of vacation.
## 2. Requests
Submit the form by March 31.
"""


def doc(name: str, text: str, template: str = "n/a") -> Parsed:
    return Parsed(Path(name), text, "text", template, "0" * 64)  # ty: ignore[invalid-argument-type]


def entry(include: bool = True, domain: str | None = "bakery", **kw: object) -> ManifestEntry:
    base: dict[str, object] = {"sha256": "0" * 64, "include": include, "reason": "r"}
    if include:
        base |= {"domain": domain, "doc_type": kw.pop("doc_type", "procedure")}
    return ManifestEntry.model_validate(base | kw)


def agent_label(**kw: object) -> ia.AgentLabel:
    base = {"domain": "bakery", "include": True, "reason": "agent", "confidence": 0.9}
    return ia.AgentLabel.model_validate(base | kw)


# ---- tools ----------------------------------------------------------------------------


def test_outline_and_section() -> None:
    assert ia.outline(POLICY) == ["Vacation Policy", "1. Entitlement", "2. Requests"]
    assert ia.section(POLICY, "entitlement") == "Employees get 30 days of vacation."
    assert "Headings:" in ia.section(POLICY, "pay scale")


def test_section_is_bounded() -> None:
    long = "# T\n## Big\n" + "word " * 2000
    assert len(ia.section(long, "Big")) <= ia.SECTION_CHARS + 4


def test_find_similar_ranks_by_overlap() -> None:
    me = doc("a.md", POLICY)
    near = doc("b.md", POLICY.replace("30", "25"))
    far = doc("c.md", RECIPE)
    out = ia.similar(me, [me, far, near])
    assert [o["file"] for o in out] == ["b.md", "c.md"]


# ---- merge: stricter wins ---------------------------------------------------------------


def test_either_exclusion_stands(repo_cfg: Config) -> None:
    m = ia.merge(
        entry(), agent_label(include=False, domain=None, flags=["non_food"]), repo_cfg.roles
    )
    assert not m.entry.include
    assert m.entry.flags == ["non_food"]
    assert any(d.startswith("include") for d in m.disagreements)

    m = ia.merge(entry(include=False, flags=["off_topic"]), agent_label(), repo_cfg.roles)
    assert not m.entry.include and m.entry.reason == "r"


def test_flags_are_a_union(repo_cfg: Config) -> None:
    m = ia.merge(entry(flags=["duplicate"]), agent_label(flags=["pii"]), repo_cfg.roles)
    assert m.entry.flags == ["duplicate", "pii"]
    assert m.disagreements == ["flags: agent adds ['pii']"]


def test_smaller_audience_domain_wins(repo_cfg: Config) -> None:
    """general (everyone) vs strategy (co-founder only): strategy."""
    m = ia.merge(entry(domain="general"), agent_label(domain="strategy"), repo_cfg.roles)
    assert (m.entry.domain, m.entry.doc_type) == ("strategy", "strategy")
    m = ia.merge(
        entry(domain="strategy", doc_type="strategy"), agent_label(domain="general"), repo_cfg.roles
    )
    assert m.entry.domain == "strategy"


def test_agreement_changes_nothing(repo_cfg: Config) -> None:
    rules = entry(domain="hr", doc_type="policy")
    m = ia.merge(rules, agent_label(domain="hr"), repo_cfg.roles)
    assert m.entry == rules and m.disagreements == []


# ---- a run, scripted ----------------------------------------------------------------------


def test_agent_calls_its_tools_and_returns_a_label() -> None:
    model = TestModel(
        custom_output_text='{"domain": null, "include": false, "flags": ["non_food"], '
        '"reason": "engine parts", "confidence": 0.8}'
    )
    d = doc("file_030.md", RECIPE, "pass")
    got = asyncio.run(ia.ask(ia.build(model), ia.Corpus(d, [d], {"flour"})))
    assert got.include is False and got.flags == ["non_food"]
    # TestModel calls every tool once: they all run on the real document, read-only.
    params = model.last_model_request_parameters
    assert params is not None
    assert {t.name for t in params.function_tools} == {
        "get_outline", "read_section", "find_similar", "check_ingredients",
    }  # fmt: skip


def test_a_label_is_the_first_json_object_and_the_rambling_after_it_is_dropped() -> None:
    text = (
        '{\n  "include": true,\n  "domain": "bakery",\n  "flags": [],\n'
        '  "reason": "A recipe.",\n  "confidence": 1\n} The next birthday of the president is'
    )
    got = ia.parse_label(text)
    assert got.include is True and got.domain == "bakery" and got.reason == "A recipe."


@pytest.mark.parametrize(
    "text",
    ["no json here", '{"include": true, "domain": "bakery"', '{"include": "maybe"}'],
)
def test_a_reply_without_a_valid_label_asks_the_model_again(text: str) -> None:
    with pytest.raises(ModelRetry):
        ia.parse_label(text)


# ---- scoring ------------------------------------------------------------------------------


def test_score_against_gold() -> None:
    gold = {
        "a": entry(domain="hr", doc_type="policy"),
        "b": entry(include=False, flags=["non_food"]),
        "c": entry(include=False, flags=["off_topic"]),
    }
    labels = {
        "a": entry(domain="general"),  # wrong domain
        "b": entry(include=False, flags=["non_food"]),
        "c": entry(),  # missed trap
    }
    s = score(labels, gold)
    assert (s.accuracy, s.trap_recall, s.flags_found) == (0.333, 0.5, 0.5)
    assert s.wrong == ["a", "c"]
