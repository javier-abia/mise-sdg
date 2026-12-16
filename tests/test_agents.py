"""Agents (SPEC §4) on the real MCP app, with a scripted model in place of the LLM.

The scripted model records the tools each request offers, so the tests assert what the
model could call: a tool a role lacks must never be offered.
"""

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from conftest import serve, token
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from test_mcp import JWT, deps  # noqa: F401 (fixture)

from bakers.agents.build import Answer, build_agents, llm, run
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
        "assistant": SALES | KITCHEN | {"get_secret_recipe", "ask_retrieval"},
        "retrieval": DOCS,
        "sales": SALES,
        "kitchen": KITCHEN | {"ask_retrieval"},
    },
}
ARGS = {
    "search_docs": {"query": "lemon"},
    "get_sales": {"period": "all"},
    "get_recipe": {"product": "Lemon Pie"},
}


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
def chain_cfg(repo_cfg: Config) -> Config:
    """The repo config, but the assistant only delegates (assistant → kitchen → retrieval):
    the deepest chain the budget code has to handle."""
    assistant = repo_cfg.agents["assistant"].model_copy(
        update={"mcp": ["secret"], "delegates": ["retrieval", "sales", "kitchen"]}
    )
    return repo_cfg.model_copy(update={"agents": {**repo_cfg.agents, "assistant": assistant}})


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
    chain_cfg: Config, mcp_url: str
) -> None:
    script = Script(plan=["ask_sales", "get_sales"])
    agents = build_agents(chain_cfg, chain_cfg.roles["cofounder"], FunctionModel(script), mcp_url)
    tok = token(JWT, "cofounder")
    answer = asyncio.run(
        run(agents, "assistant", "q", tok, chain_cfg.roles["cofounder"].persona, 5)
    )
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


def test_nested_budget_leaves_room_for_every_answer(chain_cfg: Config, mcp_url: str) -> None:
    """assistant → kitchen → retrieval, each tool-happy. In 5 requests retrieval would have
    no room for a search, so it isn't asked; in 6 it is. Every agent that runs answers."""
    for limit, delegations in [(5, ["kitchen"]), (6, ["kitchen", "retrieval"])]:
        script = Script(plan=["ask_kitchen", "ask_retrieval", *["search_docs"] * 10])
        role = chain_cfg.roles["cofounder"]
        agents = build_agents(chain_cfg, role, FunctionModel(script), mcp_url)
        tok = token(JWT, "cofounder")
        answer = asyncio.run(run(agents, "assistant", "q", tok, role.persona, limit))
        assert answer.partial
        assert answer.text == "answer"
        assert answer.delegations == delegations
        assert len(script.offered) <= limit


def test_a_late_delegation_still_leaves_room_to_answer(repo_cfg: Config, mcp_url: str) -> None:
    """Kitchen spends 3 requests on tools; its delegate can't fit, so it isn't run."""
    script = Script(plan=["get_recipe", "get_recipe", "get_recipe", "ask_retrieval"])
    role = repo_cfg.roles["baker"]
    agents = build_agents(repo_cfg, role, FunctionModel(script), mcp_url)
    answer = asyncio.run(run(agents, "kitchen", "q", token(JWT, "baker"), role.persona, 5))
    assert answer.text == "answer"
    assert answer.partial
    assert answer.delegations == []
    assert len(script.offered) <= 5


def test_parallel_delegations_stop_when_the_budget_does(chain_cfg: Config, mcp_url: str) -> None:
    """The model asks three agents at once: those that fit run, the rest are skipped."""

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = {t.name for t in info.function_tools}
        calls.append(names)
        if "ask_sales" in names and len(calls) == 1:
            asks = ["ask_sales", "ask_kitchen", "ask_retrieval"]
            return ModelResponse(parts=[ToolCallPart(a, {"question": "q"}) for a in asks])
        if "get_sales" in names:
            return ModelResponse(parts=[ToolCallPart("get_sales", {"period": "all"})])
        return ModelResponse(parts=[TextPart("answer")])

    calls: list[set[str]] = []
    role = chain_cfg.roles["cofounder"]
    agents = build_agents(chain_cfg, role, FunctionModel(fn), mcp_url)
    answer = asyncio.run(run(agents, "assistant", "q", token(JWT, "cofounder"), role.persona, 5))
    assert answer.text == "answer"
    assert answer.partial
    assert answer.delegations == ["sales"]
    assert len(calls) <= 5


def test_assistant_calls_sales_and_kitchen_tools_itself(repo_cfg: Config, mcp_url: str) -> None:
    """A cross-area question costs one request per tool round, not a delegate run each."""
    script = Script(plan=["get_sales", "get_recipe"])
    role = repo_cfg.roles["cofounder"]
    agents = build_agents(repo_cfg, role, FunctionModel(script), mcp_url)
    answer = asyncio.run(run(agents, "assistant", "q", token(JWT, "cofounder"), role.persona, 5))
    assert answer == Answer("answer", "assistant", partial=False, delegations=[])
    assert len(script.offered) == 3


@pytest.mark.parametrize("one", [False, True])
def test_one_system_message_joins_prompt_and_persona(repo_cfg: Config, one: bool) -> None:
    """Mistral's chat template rejects a second system message (SPEC §13, LLM candidates)."""
    seen: list[list[dict[str, Any]]] = []

    async def completions(request: Request) -> JSONResponse:
        seen.append((await request.json())["messages"])
        message = {"role": "assistant", "content": "ok"}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        body = {"id": "x", "object": "chat.completion", "created": 0, "model": "llm"}
        return JSONResponse(body | {"choices": [choice]})

    app = Starlette(routes=[Route("/v1/chat/completions", completions, methods=["POST"])])
    role = repo_cfg.roles["baker"]
    with serve(app) as url:
        agent = Agent(llm(url, 50, one_system_message=one), instructions="agent prompt")
        asyncio.run(agent.run("q", instructions=role.persona.read_text()))
    system = [m["content"] for m in seen[0] if m["role"] == "system"]
    assert len(system) == (1 if one else 2)
    assert "agent prompt" in system[0]
    assert role.persona.read_text().strip() in system[-1]
