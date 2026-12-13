"""One `/chat` question → typed events (SPEC §9). The API only frames them as SSE.

    route ──refused──▶ refusal, done
      │
      ▼
    entry agent (+ delegates) ──▶ status per tool call, artifact per sales result,
                                  token per answer delta (entry agent only)
      │
      ▼
    sources, [not_found], done            (error on timeout or failure)

The agent run is a task feeding a queue, so tokens leave as they are generated, and a client
that goes away cancels the run. Each question writes one JSON line to `logs/api.jsonl`:
timings, route, tool calls (names and arguments) and token counts. Never tool results or
the answer, so the secret recipe can't reach the log.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_ai import RunContext
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolReturnPart,
)
from pydantic_ai.models import Model

from bakers.agents.build import Answer, Turn, build_agents, run
from bakers.agents.router import Router
from bakers.api.render import Source, artifact, sources, status
from bakers.core.auth import Identity
from bakers.core.config import Config

log = logging.getLogger(__name__)

TIMEOUT_MESSAGE = "The answer took too long. Try again, or ask a narrower question."
ERROR_MESSAGE = "Something went wrong while answering. Try again."


@dataclass(frozen=True)
class Event:
    """One SSE event: `name` is the SSE event type, `data` its JSON payload."""

    name: str
    data: Any


@dataclass
class _Run:
    """What one question did, for the final events and the log line."""

    started: float = field(default_factory=time.perf_counter)
    first_token: float | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)  # search_docs statuses, in order

    def ms(self, at: float | None = None) -> int:
        """Milliseconds since the question arrived, until `at` (default: now)."""
        return round(1000 * ((at or time.perf_counter()) - self.started))

    def add_sources(self, new: list[Source]) -> None:
        for s in new:
            if s not in self.sources:
                self.sources.append(s)


class JsonLines:
    """Append-only JSON-lines log. One line per question; never tool results or answers."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")


class Chat:
    """Answers questions for any role. Agents are built once per role; the router (which
    embeds every example question) on first use, so the API starts without the embedder."""

    def __init__(
        self,
        cfg: Config,
        model: Model,
        router: Callable[[], Router],
        logs: JsonLines,
        mcp_url: str | None = None,
    ) -> None:
        self.cfg, self.logs = cfg, logs
        self._make_router, self._router = router, None
        self._agents = {
            name: build_agents(cfg, role, model, mcp_url) for name, role in cfg.roles.items()
        }

    def router(self) -> Router:
        if self._router is None:
            self._router = self._make_router()
        return self._router

    async def stream(self, question: str, who: Identity, token: str) -> AsyncIterator[Event]:
        r = _Run()
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "user": who.user,
            "role": who.role,
            "question": question,
        }
        try:
            async with asyncio.timeout(self.cfg.app.timeout_s):
                async for event in self._answer(question, who, token, r, record):
                    yield event
        except TimeoutError:
            record["outcome"] = "timeout"
            yield Event("error", {"message": TIMEOUT_MESSAGE})
        except Exception:
            log.exception("chat failed")
            record["outcome"] = "error"
            yield Event("error", {"message": ERROR_MESSAGE})
        finally:
            ttft = r.ms(r.first_token) if r.first_token else None
            record |= {"ttft_ms": ttft, "total_ms": r.ms(), "tools": r.tools}
            record.setdefault("outcome", "cancelled")  # the client left mid-answer
            self.logs.write(record)

    async def _answer(
        self, question: str, who: Identity, token: str, r: _Run, record: dict[str, Any]
    ) -> AsyncIterator[Event]:
        role = self.cfg.roles[who.role]
        route = await asyncio.to_thread(self.router().route, question, role)
        record["route"] = {"agent": route.agent, "reason": route.reason, "score": route.score}
        if route.agent is None:
            record["outcome"] = "refusal"
            yield Event("refusal", {"message": self.cfg.router.refusal})
            yield Event("done", {"agent": None, "partial": False, "cached": False})
            return

        # The run feeds a queue, so tokens leave as they are generated. It ends with its
        # Answer, or the exception that stopped it.
        queue: asyncio.Queue[Event | Answer | BaseException] = asyncio.Queue()

        async def events(ctx: RunContext[Turn], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for e in stream:
                for out in _translate(ctx.deps.depth, e, r):
                    queue.put_nowait(out)

        async def go(entry: str) -> None:
            try:
                answer = await run(
                    self._agents[who.role],
                    entry,
                    question,
                    token,
                    role.persona,
                    self.cfg.app.max_llm_requests,
                    events,
                )
            except Exception as e:
                queue.put_nowait(e)
            else:
                queue.put_nowait(answer)

        task = asyncio.create_task(go(route.agent))
        try:
            while not isinstance(item := await queue.get(), Answer):
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            task.cancel()  # timeout or client gone: stop spending GPU on it

        answer = item
        # Retrieval answering on its own, with no search that found anything (SPEC §6).
        found_nothing = answer.agent == "retrieval" and "ok" not in r.searches
        if r.sources:
            yield Event("sources", [s.model_dump(exclude_none=True) for s in r.sources])
        if found_nothing:
            yield Event("not_found", {})
        record |= {
            "outcome": "not_found" if found_nothing else "answer",
            "agent": answer.agent,
            "partial": answer.partial,
            "delegations": answer.delegations,
            "requests": answer.usage.requests,
            "input_tokens": answer.usage.input_tokens,
            "output_tokens": answer.usage.output_tokens,
        }
        yield Event("done", {"agent": answer.agent, "partial": answer.partial, "cached": False})


def _translate(depth: int, e: AgentStreamEvent, r: _Run) -> list[Event]:
    """An agent stream event → the SSE events it means. Only the entry agent's text is
    the answer; a delegate's text goes back to its caller as a tool result."""
    match e:
        case (
            PartStartEvent(part=TextPart(content=text))
            | PartDeltaEvent(delta=TextPartDelta(content_delta=text))
        ) if depth == 0 and text:
            if r.first_token is None:
                r.first_token = time.perf_counter()
            return [Event("token", text)]
        case FunctionToolCallEvent(part=call):
            r.tools.append(
                {
                    "tool": call.tool_name,
                    "depth": depth,
                    "args": call.args_as_dict(),
                    "at_ms": r.ms(),
                }
            )
            return [Event("status", {"message": status(call.tool_name)})]
        case FunctionToolResultEvent(part=ToolReturnPart(tool_name=tool, content=dict() as result)):
            if tool == "search_docs":
                r.searches.append(str(result.get("status")))
            r.add_sources(sources(tool, result))
            art = artifact(tool, result)
            return [Event("artifact", art.model_dump(exclude_none=True))] if art else []
    return []


class ChatRequest(BaseModel):
    """No role field, by design: the role comes only from the token (SPEC §3)."""

    model_config = {"extra": "forbid"}

    question: str
    conversation_id: str | None = None  # reserved for multi-turn memory (EXT-01)
