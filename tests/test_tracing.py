"""Tracing to Langfuse (SPEC §13 Monitoring): keys, nesting, and the secret mask. Spans go
to an in-memory exporter through Langfuse's own export path (`mask_otel_spans` included);
nothing is sent anywhere."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_api import FixedRouter, Script, mcp_url  # noqa: F401 (fixture)
from test_mcp import JWT, MARKER, deps  # noqa: F401 (fixture)

from bakers.api.chat import Chat, JsonLines
from bakers.core import tracing
from bakers.core.auth import Identity, issue_token
from bakers.core.config import Config, Settings

pytestmark = pytest.mark.unit


@pytest.fixture
def spans(tmp_path: Path) -> Iterator[InMemorySpanExporter]:
    """Tracing on, exporting through Langfuse's span processor into memory."""
    from langfuse import Langfuse
    from pydantic_ai import Agent
    from pydantic_ai.models.instrumented import InstrumentationSettings

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = Langfuse(  # one instance per public key in the SDK: a fresh key per test
        public_key=f"pk-lf-{tmp_path.name}",
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",
        tracer_provider=provider,
        span_exporter=exporter,
        mask_otel_spans=tracing.mask_secret,
        flush_at=1,
    )
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    tracing._client = client
    try:
        yield exporter
    finally:
        tracing._client = None
        Agent.instrument_all(False)
        client.shutdown()


def _ask(cfg: Config, url: str, log: Path, script: Script, role: str, q: str) -> list[str]:
    import asyncio

    chat = Chat(cfg, script.model(), FixedRouter, JsonLines(log), url)
    who = Identity(f"t-{role}", role)

    async def go() -> list[str]:
        token = issue_token(JWT, who)
        return [e.name async for e in chat.stream(q, who, token)]

    return asyncio.run(go())


def _flushed(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    lf = tracing.client()
    assert lf is not None
    lf.flush()
    return list(exporter.get_finished_spans())


def _dump(spans: list[ReadableSpan]) -> str:
    return json.dumps([{"name": s.name, **dict(s.attributes or {})} for s in spans], default=str)


def test_keys_need_both_files(tmp_path: Path) -> None:
    assert tracing.keys(tmp_path) is None
    (tmp_path / "langfuse_public_key").write_text("pk\n")
    assert tracing.keys(tmp_path) is None
    (tmp_path / "langfuse_secret_key").write_text("sk")
    assert tracing.keys(tmp_path) == ("pk", "sk")


def test_without_keys_tracing_is_off_or_refused(tmp_path: Path) -> None:
    s = Settings(secrets_dir=tmp_path)
    assert tracing.setup(s, environment="test", required=False) is None
    with pytest.raises(tracing.TracingError, match="langfuse_public_key"):
        tracing.setup(s, environment="test", required=True)
    assert tracing.start_turn("u", "baker", "q") is None


def test_a_question_is_one_trace_with_the_agents_inside(
    repo_cfg: Config,
    mcp_url: str,  # noqa: F811
    tmp_path: Path,
    spans: InMemorySpanExporter,
) -> None:
    log = tmp_path / "api.jsonl"
    script = Script([("search_docs", {"query": "fire exit"})], "Use the stairs.")
    _ask(repo_cfg, mcp_url, log, script, "baker", "Where is the fire exit?")
    got = _flushed(spans)
    [root] = [s for s in got if s.name == "chat"]
    assert root.parent is None
    assert {s.context.trace_id for s in got} == {root.context.trace_id}
    assert any(s.name == "execute_tool search_docs" for s in got)
    assert json.loads(log.read_text().splitlines()[-1])["trace_id"] == format(
        root.context.trace_id, "032x"
    )
    out = dict(root.attributes or {})
    assert "Use the stairs." in str(out.get("langfuse.observation.output"))


def test_the_secret_recipe_never_reaches_the_exporter(
    repo_cfg: Config,
    mcp_url: str,  # noqa: F811
    tmp_path: Path,
    spans: InMemorySpanExporter,
) -> None:
    """The co-founder's run reads the recipe; the answer quotes it. Its trace keeps the
    shape (which tools ran, tokens) and loses every piece of content that held it."""
    log = tmp_path / "api.jsonl"
    script = Script([("get_secret_recipe", {})], f"It needs {MARKER} cheese.")
    events = _ask(repo_cfg, mcp_url, log, script, "cofounder", "The secret cheesecake?")
    assert "token" in events
    got = _flushed(spans)
    assert any(s.name == "execute_tool get_secret_recipe" for s in got)
    assert MARKER not in _dump(got)
    assert any((s.attributes or {}).get("bakers.redacted") for s in got)


def test_runs_without_the_secret_are_not_masked(
    repo_cfg: Config,
    mcp_url: str,  # noqa: F811
    tmp_path: Path,
    spans: InMemorySpanExporter,
) -> None:
    script = Script([("search_docs", {"query": "fire exit"})], "Use the stairs.")
    _ask(repo_cfg, mcp_url, tmp_path / "api.jsonl", script, "cofounder", "Fire exit?")
    got = _flushed(spans)
    assert not any((s.attributes or {}).get("bakers.redacted") for s in got)
    assert "Use the stairs." in _dump(got)
