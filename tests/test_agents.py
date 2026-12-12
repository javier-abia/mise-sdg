"""Agents (SPEC §4) on the real MCP app, with a scripted model in place of the LLM.

The scripted model records the tools each request offers, so the tests assert what the
model could call: a tool a role lacks must never be offered.
"""

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from conftest import serve, token
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_mcp import JWT, deps  # noqa: F401 (fixture)

from bakers.agents.build import Answer, build_agents, run
from bakers.core.config import Config
from bakers.mcp.server import Deps, build_app

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]

# Every tool each role's agents may be offered: MCP tools plus delegates.
DOCS = {"search_docs"}
SALES = {"get_sales", "get_ratings", "sales_report"}
KITCHEN = {"get_recipe", "scale_recipe", "convert_units", "find_by_allergen"}
EXPECTED = {
    "baker": {"retrieval": DOCS, "kitchen": KITCHEN | {"ask_retrieval"}},
    "sales": {"sales": SALES},
    "hr": {"retrieval": DOCS},
    "cofounder": {
        "assistant": {"get_secret_recipe", "ask_retrieval", "ask_sales", "ask_kitchen"},
        "retrieval": DOCS,
        "sales": SALES,
        "kitchen": KITCHEN | {"ask_retrieval"},
    },
}
ARGS = {"search_docs": {"query": "lemon"}, "get_sales": {"period": "all"}}


@dataclass
class Script:
    """A stand-in LLM. Calls the first tool of `plan` it is offered, else answers."""

    plan: list[str] = field(default_factory=list)
    offered: list[set[str]] = field(default_factory=list)  # tools offered, per request
    instructions: list[str] = field(default_factory=list)

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = {t.name for t in info.function_tools}
        self.offered.append(names)
        self.instructions.append(info.instructions or "")
        for tool in self.plan:
            if tool in names:
                self.plan.remove(tool)
                args = {"question": "q"} if tool.startswith("ask_") else ARGS.get(tool, {})
                return ModelResponse(parts=[ToolCallPart(tool, args)])
        return ModelResponse(parts=[TextPart("answer")])


@pytest.fixture(scope="module")
def mcp_url(repo_cfg: Config, deps: Deps) -> Iterator[str]:  # noqa: F811
    with serve(build_app(repo_cfg, deps)) as u:
        yield u


def offered(cfg: Config, url: str, role: str, agent: str) -> set[str]:
    script = Script()
    agents = build_agents(cfg, cfg.roles[role], FunctionModel(script), url)
    answer = asyncio.run(run(agents, agent, "q", token(JWT, role), cfg.roles[role].persona, 5))
    assert answer.text == "answer"
    return script.offered[0]


@pytest.mark.parametrize("role", EXPECTED)
def test_role_gets_only_its_agents_and_tools(repo_cfg: Config, mcp_url: str, role: str) -> None:
    agents = build_agents(repo_cfg, repo_cfg.roles[role], FunctionModel(Script()), mcp_url)
    assert set(agents) == set(EXPECTED[role])
    for agent, tools in EXPECTED[role].items():
        assert offered(repo_cfg, mcp_url, role, agent) == tools, agent


def test_delegation_runs_the_delegate_with_the_callers_token(
    repo_cfg: Config, mcp_url: str
) -> None:
    script = Script(plan=["ask_sales", "get_sales"])
    agents = build_agents(repo_cfg, repo_cfg.roles["cofounder"], FunctionModel(script), mcp_url)
    tok = token(JWT, "cofounder")
    answer = asyncio.run(run(agents, "assistant", "q", tok, repo_cfg.roles["cofounder"].persona, 5))
    assert answer == Answer("answer", "assistant", partial=False, delegations=["sales"])
    # assistant → ask_sales; sales → get_sales (over MCP); sales answers; assistant answers.
    assert len(script.offered) == 4
    assert "get_sales" in script.offered[1]


def test_persona_goes_to_the_entry_agent_only(repo_cfg: Config, mcp_url: str) -> None:
    script = Script(plan=["ask_retrieval"])
    role = repo_cfg.roles["baker"]
    agents = build_agents(repo_cfg, role, FunctionModel(script), mcp_url)
    asyncio.run(run(agents, "kitchen", "q", token(JWT, "baker"), role.persona, 5))
    persona = role.persona.read_text().strip()
    entry, delegate = script.instructions[0], script.instructions[1]
    assert persona in entry
    assert persona not in delegate


def test_budget_ends_in_a_partial_answer(repo_cfg: Config, mcp_url: str) -> None:
    """A model that never stops calling tools still answers within the request limit."""
    script = Script(plan=["search_docs"] * 10)
    role = repo_cfg.roles["hr"]
    agents = build_agents(repo_cfg, role, FunctionModel(script), mcp_url)
    answer = asyncio.run(run(agents, "retrieval", "q", token(JWT, "hr"), role.persona, 3))
    assert answer.partial
    assert answer.text == "answer"
    assert len(script.offered) == 3
    assert script.offered[-1] == set()


def test_nested_budget_leaves_room_for_every_answer(repo_cfg: Config, mcp_url: str) -> None:
    """assistant → kitchen → retrieval, each tool-happy: all three still answer in 5."""
    script = Script(plan=["ask_kitchen", "ask_retrieval", *["search_docs"] * 10])
    role = repo_cfg.roles["cofounder"]
    agents = build_agents(repo_cfg, role, FunctionModel(script), mcp_url)
    answer = asyncio.run(run(agents, "assistant", "q", token(JWT, "cofounder"), role.persona, 5))
    assert answer.partial
    assert answer.text == "answer"
    assert answer.delegations == ["kitchen", "retrieval"]
    assert len(script.offered) == 5
