"""Agents (SPEC §4): one PydanticAI agent per agents.yaml entry, built for one role.

What a role lacks is never registered, so the model can't call it:
- MCP mounts: only those in `capabilities(role)` (the MCP server checks the JWT again).
- Delegates: an agent calls another (`ask_<name>`) only if the role has that agent too.

A question runs as one budget of `max_llm_requests`, shared by every delegation. Every
agent above the current one still has to answer, so one request per level is kept back:
- an agent loses its tools when its next request would leave no room for its own answer;
- a delegate runs only if one tool call, its answer and its caller's answer still fit,
  else the caller gets a "no budget" note instead. Every agent needs a tool to know
  anything, so a delegate without room for one would only make an answer up.
  Delegates run one at a time, so each check sees what the ones before it spent, even
  when the model asks for several at once.
Either way the answer is `partial`.

The role's persona goes into the entry agent's instructions only (SPEC §14).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import pydantic_ai
from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.agent import EventStreamHandler
from pydantic_ai.capabilities import PrepareTools
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage, UsageLimits

from bakers.core.access import MOUNTS, capabilities
from bakers.core.config import AgentSpec, Config, Role

setattr(pydantic_ai, "BANNER_ENABLED", False)  # noqa: B010 (typed Literal[True]); we own output

OUT_OF_STEPS = "I ran out of steps before I could answer. Try a narrower question."
NO_BUDGET = "Not asked: no steps left. Answer with what you have."


@dataclass
class Trace:
    """What one question did, shared by the entry agent and every delegate."""

    partial: bool = False
    delegations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Turn:
    """Run deps: who is asking (their JWT goes to MCP as is), how deep this agent runs, and
    who hears every agent's stream events (the API turns them into SSE)."""

    token: str
    trace: Trace
    depth: int = 0
    events: EventStreamHandler["Turn"] | None = None


@dataclass(frozen=True)
class Answer:
    text: str
    agent: str
    partial: bool
    delegations: list[str]
    usage: RunUsage = field(default_factory=RunUsage, compare=False)  # every agent's, summed


def llm(url: str, max_tokens: int, one_system_message: bool = False) -> Model:
    """The generator on llama-server's OpenAI-compatible API (one model loaded).
    `one_system_message` joins the agent's prompt and the persona into one system message, for
    chat templates that reject a second one (Mistral's). Qwen3-4B keeps them apart: joined, it
    answered docs-23 and docs-27 "not found" without searching, in 2 runs of 2 (SPEC §13)."""
    provider = OpenAIProvider(base_url=f"{url}/v1", api_key="local")
    profile = OpenAIModelProfile(
        openai_chat_supports_multiple_system_messages=not one_system_message
    )
    settings = ModelSettings(max_tokens=max_tokens)
    return OpenAIChatModel("llm", provider=provider, profile=profile, settings=settings)


def _room(ctx: RunContext[Turn], needed: int) -> bool:
    """Whether `needed` more requests fit, after one per agent above this one."""
    limit = ctx.usage_limits.request_limit if ctx.usage_limits else None
    return limit is None or ctx.usage.requests + needed + ctx.deps.depth <= limit


async def _budget(ctx: RunContext[Turn], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    # Offering tools on this request means one more for the answer after the tool call.
    if tools and not _room(ctx, 2):
        ctx.deps.trace.partial = True
        return []
    return tools


def _delegate(name: str, spec: AgentSpec, agent: Agent[Turn, str]) -> Tool[Turn]:
    async def ask(ctx: RunContext[Turn], question: str) -> str:
        # The delegate's tool call and answer, then this agent's answer.
        if not _room(ctx, 3):
            ctx.deps.trace.partial = True
            return NO_BUDGET
        ctx.deps.trace.delegations.append(name)
        deps = replace(ctx.deps, depth=ctx.deps.depth + 1)
        result = await agent.run(
            question,
            deps=deps,
            usage=ctx.usage,
            usage_limits=ctx.usage_limits,
            event_stream_handler=ctx.deps.events,
        )
        return result.output

    # Sequential, so each call's budget check sees what the calls before it spent.
    return Tool(
        ask, name=f"ask_{name}", description=spec.description, takes_ctx=True, sequential=True
    )


def build_agents(
    cfg: Config, role: Role, model: Model, mcp_url: str | None = None
) -> dict[str, Agent[Turn, str]]:
    """The role's agents by name, each wired only to what the role may reach."""
    mcp_url = mcp_url or cfg.settings.mcp_url
    caps = set(capabilities(role))
    built: dict[str, Agent[Turn, str]] = {}

    def make(name: str) -> Agent[Turn, str]:
        if name in built:
            return built[name]
        spec = cfg.agents[name]
        toolsets = [
            MCPToolset[Turn](
                f"{mcp_url}/{mount}/mcp",
                id=mount,
                auth=lambda ctx: ctx.deps.token,
                include_return_schema=False,
            )
            for mount in spec.mcp
            if MOUNTS[mount] in caps
        ]
        tools = [_delegate(d, cfg.agents[d], make(d)) for d in spec.delegates if d in role.agents]
        built[name] = Agent(
            model,
            name=name,
            deps_type=Turn,
            instructions=spec.prompt.read_text(),
            toolsets=toolsets,
            tools=tools,
            capabilities=[PrepareTools(_budget)],
        )
        return built[name]

    for name in role.agents:
        make(name)
    return built


async def run(
    agents: Mapping[str, Agent[Turn, str]],
    entry: str,
    question: str,
    token: str,
    persona: Path,
    max_requests: int,
    events: EventStreamHandler[Turn] | None = None,
) -> Answer:
    """Answer `question` with `entry`, in the asking role's voice. `events` hears the stream
    events of the entry agent and of every delegate (`ctx.deps.depth` tells them apart)."""
    trace, usage = Trace(), RunUsage()
    try:
        result = await agents[entry].run(
            question,
            deps=Turn(token=token, trace=trace, events=events),
            instructions=persona.read_text(),
            usage=usage,
            usage_limits=UsageLimits(request_limit=max_requests),
            event_stream_handler=events,
        )
        text = result.output
    except UsageLimitExceeded:  # backstop: the tool budget should end runs before this
        text, trace.partial = OUT_OF_STEPS, True
    return Answer(text, entry, trace.partial, trace.delegations, usage)
