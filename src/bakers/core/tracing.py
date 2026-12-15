"""Tracing to Langfuse (SPEC §13 Monitoring): every agent run, LLM call and tool call as
OpenTelemetry spans, through PydanticAI's instrumentation.

On when both keys are in `secrets/` (`langfuse_public_key`, `langfuse_secret_key`); the api
runs without them, the evals refuse to.

The secret recipe never leaves the process (SPEC §3). It enters a run only as the result of
`get_secret_recipe`, and from then on rides in that run's spans: the tool span, the next LLM
call's input, the agent's messages and final answer. `mask_secret` blanks the content of
every span that holds such a result, at export, before anything is sent. If the mask fails,
Langfuse drops the whole batch: it fails closed.
"""

import contextvars
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langfuse import Langfuse
    from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult

    from bakers.core.config import Settings

SECRET_TOOL = "get_secret_recipe"
REDACTED = "[redacted: restricted recipe]"
KEYS = ("langfuse_public_key", "langfuse_secret_key")

# Span attributes that carry content (prompts, tool results, answers). Names, ids, timings
# and token counts stay, so a masked trace still shows what ran and how long it took.
CONTENT = (
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.call.result",
    "tool_response",
    "final_result",
    "pydantic_ai.all_messages",
    "langfuse.observation.input",
    "langfuse.observation.output",
)
MESSAGES = ("gen_ai.input.messages", "gen_ai.output.messages", "pydantic_ai.all_messages")


class TracingError(Exception):
    """Langfuse is required here but not configured or not reachable."""


def keys(secrets_dir: Path) -> tuple[str, str] | None:
    """(public, secret), or None when either file is missing or empty."""
    got = [
        (secrets_dir / k).read_text().strip() if (secrets_dir / k).is_file() else "" for k in KEYS
    ]
    return (got[0], got[1]) if all(got) else None


def _holds_secret(name: str, attributes: Any) -> bool:
    if name == f"execute_tool {SECRET_TOOL}" or attributes.get("gen_ai.tool.name") == SECRET_TOOL:
        return True
    for key in MESSAGES:
        raw = attributes.get(key)
        if not isinstance(raw, str) or SECRET_TOOL not in raw:
            continue
        try:
            messages = json.loads(raw)
        except ValueError:
            return True  # can't tell: treat as holding it
        for m in messages if isinstance(messages, list) else []:
            for p in m.get("parts", []) if isinstance(m, dict) else []:
                if p.get("type") == "tool_call_response" and p.get("name") == SECRET_TOOL:
                    return True
    return False


def mask_secret(*, params: "MaskOtelSpansParams") -> "MaskOtelSpansResult":
    """Blank the content of every span that holds a `get_secret_recipe` result."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for ident, span in params.spans.items():
        if _holds_secret(span.name, span.attributes):
            present = [k for k in CONTENT if k in span.attributes]
            patches[ident] = OtelSpanPatch(
                delete_attributes=present, set_attributes={"bakers.redacted": True}
            )
    return MaskOtelSpansResult(span_patches=patches)


_client: "Langfuse | None" = None


def setup(settings: "Settings", *, environment: str, required: bool) -> "Langfuse | None":
    """Start the Langfuse client and instrument every PydanticAI agent. Idempotent.
    Without keys: None, or `TracingError` when `required` (the evals)."""
    global _client
    if _client is not None:
        return _client
    found = keys(settings.secrets_dir)
    if found is None:
        if required:
            raise TracingError(
                f"Langfuse keys missing: put them in {settings.secrets_dir}/"
                f"{{{','.join(KEYS)}}} (cloud.langfuse.com → project settings → API keys)"
            )
        return None
    from langfuse import Langfuse
    from pydantic_ai import Agent

    client = Langfuse(
        public_key=found[0],
        secret_key=found[1],
        base_url=settings.langfuse_url,
        environment=environment,
        mask_otel_spans=mask_secret,
    )
    if required and not client.auth_check():
        raise TracingError(f"Langfuse rejected the keys at {settings.langfuse_url}")
    Agent.instrument_all()
    _client = client
    return client


def client() -> "Langfuse | None":
    return _client


@dataclass
class Turn:
    """One `/chat` question's trace: its root span, and the context its work runs in (the
    rewrite and the agent task), so their spans nest under it. Not made current in the
    caller: `Chat.stream` is a generator, and its consumer must not inherit the span."""

    span: Any
    context: contextvars.Context

    @property
    def trace_id(self) -> str:
        return str(self.span.trace_id)

    def finish(self, answer: str, tools: list[str], metadata: dict[str, Any]) -> None:
        out = REDACTED if SECRET_TOOL in tools else answer
        self.span.update(output=out, metadata=metadata)
        self.span.end()


def start_turn(user: str, role: str, question: str) -> Turn | None:
    """A trace for one question (None when tracing is off). Its parent is whatever span is
    current, e.g. the eval's experiment item."""
    if _client is None:
        return None
    from langfuse import propagate_attributes
    from opentelemetry import context as otel_context
    from opentelemetry import trace

    span = _client.start_observation(name="chat", as_type="chain", input=question)
    ctx = contextvars.copy_context()

    def enter() -> None:
        otel_context.attach(trace.set_span_in_context(span._otel_span))
        propagate_attributes(user_id=user, tags=[f"role:{role}"], trace_name="chat").__enter__()

    ctx.run(enter)  # only `ctx` changes; it is dropped with the Turn
    return Turn(span, ctx)
