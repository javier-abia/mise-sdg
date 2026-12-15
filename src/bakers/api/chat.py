"""One `/chat` question → typed events (SPEC §9). The API only frames them as SSE.

    route ──refused──▶ refusal, done
      │   ──smalltalk──▶ token (the role's greeting), done
      │
      ▼
    entry agent (+ delegates) ──▶ status per tool call, artifact per sales result,
                                  token per answer delta (entry agent only)
      │
      ▼
    sources, [not_found], done            (error on timeout or failure)

Follow-ups (SPEC §9): the client sends back the `context` from the last `done`, which holds
the last question as it was answered. With one, the new question is first rewritten to stand
alone ("and the brownie?" → "How much time do I need to make the brownie?"); the router and
the agent see only the rewrite, and `done` returns it as the next context. The context only
ever holds the user's own questions (or a rewrite of them), never answers or tool results,
so the secret never gets in.

The agent run is a task feeding a queue, so tokens leave as they are generated, and a client
that goes away cancels the run. Each question writes one JSON line to `logs/api.jsonl`:
timings, route, tool calls (names and argument names) and token counts. Never tool results,
argument values or the answer: the model may copy the secret recipe into any of them.

Known gap: text the entry agent writes before a tool call, in the same response, is
streamed as part of the answer. Holding it back would mean holding every response until it
ends; in live runs on Qwen3-4B-Instruct the model has not written such text.
"""

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, field_validator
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
from bakers.agents.rewrite import MAX_QUESTION, Rewriter
from bakers.agents.router import Router
from bakers.api.render import Source, artifact, sources, status
from bakers.core import tracing
from bakers.core.auth import Identity
from bakers.core.config import Config
from bakers.kitchen.recipes import NO_RECIPE

log = logging.getLogger(__name__)

TIMEOUT_MESSAGE = "The answer took too long. Try again, or ask a narrower question."
ERROR_MESSAGE = "Something went wrong while answering. Try again."
RECIPE_LOOKUPS = {"get_recipe", "scale_recipe"}
# The retrieval prompt's reply to a question that names no product ("how long does it
# take?") that the rewrite couldn't complete either: nothing to search for yet.
ASK_PRODUCT = "Which product do you mean?"


class Context(BaseModel):
    """What a follow-up may refer to (SPEC §9): the last question, standalone. Only the
    user's own words, never answers or tool results."""

    model_config = {"extra": "ignore"}  # a field this version doesn't know is dropped

    question: str | None = None

    @field_validator("question", mode="before")
    @classmethod
    def _drop_bad(cls, v: object) -> str | None:
        # Dropped, not a 422 (SPEC §9). Too long can't be a question the API answered.
        if not isinstance(v, str) or not 0 < len(v := v.strip()) <= MAX_QUESTION:
            return None
        return v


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
    recipe_missed: bool = False  # get/scale_recipe named a recipe that doesn't exist
    # Every tool result, in order, when the caller asked for them (the eval's judge only:
    # never logged, never sent to the client).
    results: list[dict[str, Any]] | None = None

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
        self.rewriter = Rewriter(model, cfg.rewrite.prompt, cfg.rewrite.max_tokens)
        self._make_router, self._router = router, None
        self._router_lock = threading.Lock()
        self._agents = {
            name: build_agents(cfg, role, model, mcp_url) for name, role in cfg.roles.items()
        }

    def router(self) -> Router:
        """Blocking (the first call embeds every example): call it from a thread."""
        with self._router_lock:
            if self._router is None:
                self._router = self._make_router()
            return self._router

    async def stream(
        self,
        question: str,
        who: Identity,
        token: str,
        context: Context | None = None,
        tool_results: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[Event]:
        """`tool_results`, when given, collects every tool result (any depth) for the eval."""
        r = _Run(results=tool_results)
        ctx = context or Context()
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "user": who.user,
            "role": who.role,
            "question": question,
        }
        # The deadline is checked on every wait inside `_answer`, never around a `yield`: a
        # timeout there would cancel whoever consumes this stream, not the run.
        deadline = asyncio.get_running_loop().time() + self.cfg.app.timeout_s
        traced = tracing.start_turn(who.user, who.role, question)
        if traced:
            record["trace_id"] = traced.trace_id
        answer: list[str] = []
        try:
            async for event in self._answer(question, ctx, who, token, r, record, deadline, traced):
                if event.name == "token":
                    answer.append(event.data)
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
            if traced:
                tools = [t["tool"] for t in r.tools]
                keep = ("outcome", "agent", "route", "partial", "ttft_ms", "total_ms", "tools")
                traced.finish("".join(answer), tools, {k: record[k] for k in keep if k in record})

    async def _rewrite(self, previous: str, question: str, record: dict[str, Any]) -> str:
        """`question` made standalone with `previous`, or as asked if the call fails."""
        t = time.perf_counter()
        try:
            rw = await self.rewriter(previous, question)
        except Exception:
            log.warning("rewrite failed; answering the question as asked", exc_info=True)
            record["rewrite"] = {"question": None, "ms": round(1000 * (time.perf_counter() - t))}
            return question
        record["rewrite"] = {
            "question": rw.question,  # the user's words, rephrased: no tool output
            "ms": round(1000 * (time.perf_counter() - t)),
            "input_tokens": rw.usage.input_tokens,
            "output_tokens": rw.usage.output_tokens,
        }
        return rw.question

    async def _answer(
        self,
        question: str,
        ctx: Context,
        who: Identity,
        token: str,
        r: _Run,
        record: dict[str, Any],
        deadline: float,
        traced: tracing.Turn | None = None,
    ) -> AsyncIterator[Event]:
        loop = asyncio.get_running_loop()
        # The rewrite and the agents run in the trace's context, so their spans nest under it.
        in_trace = traced.context if traced else None
        role = self.cfg.roles[who.role]
        router = await asyncio.wait_for(asyncio.to_thread(self.router), deadline - loop.time())
        if ctx.question and not router.smalltalk(question):
            rewrite = asyncio.create_task(
                self._rewrite(ctx.question, question, record), context=in_trace
            )
            question = await asyncio.wait_for(rewrite, deadline - loop.time())
        routing = asyncio.to_thread(router.route, question, role)
        route = await asyncio.wait_for(routing, deadline - loop.time())
        record["route"] = {"agent": route.agent, "reason": route.reason, "score": route.score}
        kept = ctx.model_dump(exclude_none=True)  # no agent ran: the context stays as it was
        if route.reason == "smalltalk":
            record |= {"outcome": "smalltalk", "requests": 0}
            yield Event("token", role.greeting)
            yield Event("done", {"agent": None, "partial": False, "context": kept})
            return
        if route.agent is None:
            record["outcome"] = "refusal"
            yield Event("refusal", {"message": self.cfg.router.refusal})
            yield Event("done", {"agent": None, "partial": False, "context": kept})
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

        task = asyncio.create_task(go(route.agent), context=in_trace)
        try:
            while not isinstance(
                item := await asyncio.wait_for(queue.get(), deadline - loop.time()), Answer
            ):
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            task.cancel()  # timeout or client gone: stop spending GPU on it

        answer = item
        if r.first_token is None and answer.text:  # e.g. out of steps: nothing streamed
            yield Event("token", answer.text)
        # Retrieval answering on its own, with no search that found anything (SPEC §6), or
        # the kitchen after a recipe it looked up was missing (the secret's is never there)
        # and no tool found anything.
        asked_back = answer.agent == "retrieval" and answer.text.strip() == ASK_PRODUCT
        found_nothing = (
            answer.agent == "retrieval" and "ok" not in r.searches and not asked_back
        ) or (answer.agent == "kitchen" and r.recipe_missed and not r.sources)
        if r.sources:
            yield Event("sources", [s.model_dump(exclude_none=True) for s in r.sources])
        if found_nothing:
            yield Event("not_found", {})
        # The question as answered: what the next follow-up refers back to.
        out = Context(question=question)
        record |= {
            "outcome": "not_found" if found_nothing else "answer",
            "agent": answer.agent,
            "partial": answer.partial,
            "delegations": answer.delegations,
            "requests": answer.usage.requests,
            "input_tokens": answer.usage.input_tokens,
            "output_tokens": answer.usage.output_tokens,
        }
        yield Event(
            "done",
            {
                "agent": answer.agent,
                "partial": answer.partial,
                "context": out.model_dump(exclude_none=True),
            },
        )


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
                    "args": sorted(call.args_as_dict()),  # names only: values may quote the secret
                    "at_ms": r.ms(),
                }
            )
            return [Event("status", {"message": status(call.tool_name)})]
        case FunctionToolResultEvent(part=ToolReturnPart(tool_name=tool, content=content)) if (
            r.results is not None
        ):
            r.results.append({"tool": tool, "depth": depth, "result": content})
            return _translate_result(tool, content, r)
        case FunctionToolResultEvent(part=ToolReturnPart(tool_name=tool, content=content)):
            return _translate_result(tool, content, r)
    return []


def _translate_result(tool: str, content: Any, r: _Run) -> list[Event]:
    match content:
        case dict() as result:
            if tool == "search_docs":
                r.searches.append(str(result.get("status")))
            r.add_sources(sources(tool, result))
            art = artifact(tool, result)
            return [Event("artifact", art.model_dump(exclude_none=True))] if art else []
        # A tool error comes back as text (pydantic-ai's MCP client hands it to the model).
        case str() as err:
            if tool in RECIPE_LOOKUPS and err.startswith(NO_RECIPE):
                r.recipe_missed = True
    return []


class ChatRequest(BaseModel):
    """No role field, by design: the role comes only from the token (SPEC §3)."""

    model_config = {"extra": "forbid"}

    question: str
    context: Context | None = None  # the last `done`'s, sent back (SPEC §9)
    conversation_id: str | None = None  # accepted but unused: saved chats are out of scope for v1

    @field_validator("context", mode="before")
    @classmethod
    def _drop_bad_context(cls, v: object) -> object:
        return v if isinstance(v, dict) else None  # dropped, not a 422 (SPEC §9)
