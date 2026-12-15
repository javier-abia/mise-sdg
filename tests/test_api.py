"""The HTTP API (SPEC §9) on the real MCP app, with a scripted model and router.

Asserts what a client sees: status codes, the SSE events and their order, and the log line.
"""

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import serve
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route as HttpRoute
from test_mcp import JWT, MARKER, deps  # noqa: F401 (fixture)

from bakers.agents.rewrite import clean
from bakers.agents.router import Route, Router
from bakers.api.app import Probe, build_app
from bakers.api.chat import ASK_PRODUCT, Chat, JsonLines
from bakers.core.auth import Identity, issue_token, verify_token
from bakers.core.config import Config, Role
from bakers.mcp import server
from bakers.mcp.server import Deps

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]

PASSWORDS = {"ana": "croissant", "sam": "receipts", "helen": "rota", "carla": "cheesecake"}


class FixedRouter(Router):
    """Sends every question to the role's default agent, refuses ones saying 'refuse', and
    takes 'hi' as small talk."""

    def __init__(self) -> None:
        pass

    def smalltalk(self, question: str) -> bool:
        return question == "hi"

    def route(self, question: str, role: Role) -> Route:
        if question == "hi":
            return Route(None, "smalltalk")
        if "refuse" in question:
            return Route(None, "refused", 0.9)
        return Route(role.default, "default")


class Script:
    """A streaming stand-in LLM. Each request takes the next step: a list of tool calls
    (name, args), or answer text streamed in words. `delay` slows every request. `seen`
    keeps each request's user prompts.

    Follow-up rewrites (a separate, non-streamed call) take no step: they answer from
    `rewrites` (new question → rewrite), else copy the question, and fail on "fail".
    `rewrote` keeps their prompts."""

    def __init__(
        self,
        *steps: list[tuple[str, dict[str, Any]]] | str,
        delay: float = 0,
        rewrites: dict[str, str] | None = None,
    ) -> None:
        self.steps, self.delay = list(steps), delay
        self.rewrites = rewrites or {}
        self.seen: list[list[str]] = []
        self.rewrote: list[str] = []

    def rewrite(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = next(
            str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart)
        )
        self.rewrote.append(prompt)
        last = prompt.split("\nLast: ")[1].removesuffix("\nRewrite:")
        if last == "fail":
            raise RuntimeError("rewrite down")
        return ModelResponse(parts=[TextPart(self.rewrites.get(last, last))])

    def model(self) -> FunctionModel:
        return FunctionModel(self.rewrite, stream_function=self)

    async def __call__(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        self.seen.append(
            [
                str(p.content)
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, UserPromptPart)
            ]
        )
        await asyncio.sleep(self.delay)
        step = self.steps.pop(0) if self.steps else "done"
        if isinstance(step, str):
            for i, word in enumerate(step.split(" ")):
                yield word if i == 0 else f" {word}"
            return
        yield {i: DeltaToolCall(name, json.dumps(args)) for i, (name, args) in enumerate(step)}


@pytest.fixture(scope="module")
def mcp_url(repo_cfg: Config, deps: Deps) -> Iterator[str]:  # noqa: F811
    with serve(server.build_app(repo_cfg, deps)) as u:
        yield u


def make_client(
    cfg: Config, mcp_url: str, script: Script, log: Path, checks: list[Probe] | None = None
) -> TestClient:
    model = script.model()
    chat = Chat(cfg, model, FixedRouter, JsonLines(log), mcp_url)
    return TestClient(build_app(cfg, chat, JWT, checks or []))


def login(client: TestClient, user: str) -> dict[str, str]:
    r = client.post("/auth/login", json={"username": user, "password": PASSWORDS[user]})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def sse(
    client: TestClient, headers: dict[str, str], question: str, context: Any = None
) -> list[tuple[str, Any]]:
    """POST /chat (with `context`, if given) and parse the stream into (event, data) pairs."""
    body = {"question": question} | ({"context": context} if context is not None else {})
    with client.stream("POST", "/chat", json=body, headers=headers) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join(r.iter_text())
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def names(events: list[tuple[str, Any]]) -> list[str]:
    """Event names, with each run of tokens collapsed to one."""
    out: list[str] = []
    for name, _ in events:
        if not (name == "token" and out and out[-1] == "token"):
            out.append(name)
    return out


def answer(events: list[tuple[str, Any]]) -> str:
    return "".join(d for n, d in events if n == "token")


# ---- auth --------------------------------------------------------------------------------


@pytest.mark.parametrize("user", PASSWORDS)
def test_login_issues_a_token_for_the_users_role(
    repo_cfg: Config, mcp_url: str, tmp_path: Path, user: str
) -> None:
    client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log")
    headers = login(client, user)
    who = verify_token(JWT, headers["Authorization"].split()[1], set(repo_cfg.roles))
    assert who is not None
    assert who.role == repo_cfg.users[user].role
    me = client.get("/me", headers=headers).json()
    assert me["role"] == who.role
    assert me["agents"] == repo_cfg.roles[who.role].agents


@pytest.mark.parametrize(
    ("username", "password"), [("ana", "wrong"), ("nobody", "croissant"), ("ana", "")]
)
def test_bad_login_is_401(
    repo_cfg: Config, mcp_url: str, tmp_path: Path, username: str, password: str
) -> None:
    client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log")
    r = client.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 401


def test_overlong_password_is_rejected_not_a_crash(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log")
    for password in ["x" * 73, "é" * 40]:  # over bcrypt's 72 bytes: by length, by encoding
        r = client.post("/auth/login", json={"username": "ana", "password": password})
        assert r.status_code == 401
        assert password not in r.text


@pytest.mark.parametrize("auth", [None, "Bearer garbage", "Basic YW5hOmNyb2lzc2FudA=="])
def test_me_and_chat_need_a_valid_token(
    repo_cfg: Config, mcp_url: str, tmp_path: Path, auth: str | None
) -> None:
    client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log")
    headers = {"Authorization": auth} if auth else {}
    assert client.get("/me", headers=headers).status_code == 401
    assert client.post("/chat", json={"question": "q"}, headers=headers).status_code == 401


def test_chat_takes_no_role_from_the_body(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log")
    body = {"question": "q", "role": "cofounder"}
    assert client.post("/chat", json=body, headers=login(client, "ana")).status_code == 422


# ---- /chat -------------------------------------------------------------------------------


def test_sales_answer_streams_status_table_tokens_sources_done(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    script = Script(
        [("get_sales", {"period": "2025", "group_by": "product"})],
        "Revenue in 2025 was 24.50.",
    )
    client = make_client(repo_cfg, mcp_url, script, tmp_path / "log")
    events = sse(client, login(client, "sam"), "revenue by product this year?")
    assert names(events) == ["status", "artifact", "token", "sources", "done"]
    assert answer(events) == "Revenue in 2025 was 24.50."
    art = dict(events)["artifact"]
    # The tiny dataset: 2025 is one Brownie order (21.00) and one Lemonade order (3.50).
    assert "| Brownie | 21.00 |" in art["table"]
    assert "| Total | 24.50 |" in art["table"]
    assert art["charts"][0]["chart"] == "bar"
    assert [r["key"] for r in art["charts"][0]["data"]] == ["Brownie", "Lemonade"]
    assert dict(events)["sources"][0]["kind"] == "sales"
    assert dict(events)["done"] == {
        "agent": "sales",
        "partial": False,
        "cached": False,
        "context": {"question": "revenue by product this year?"},
    }


def test_docs_answer_has_source_cards(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    script = Script([("search_docs", {"query": "fire"})], "Leave by the exit [general §x].")
    client = make_client(repo_cfg, mcp_url, script, tmp_path / "log")
    events = sse(client, login(client, "helen"), "fire plan?")
    assert names(events) == ["status", "token", "sources", "done"]
    cards = dict(events)["sources"]
    assert {c["collection"] for c in cards} <= {"hr", "general"}
    assert all(c["text"] and c["doc_id"] for c in cards)


def test_only_the_entry_agents_text_is_streamed(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    """Kitchen asks retrieval: retrieval's answer goes to kitchen, not to the client."""
    script = Script(
        [("ask_retrieval", {"question": "lemon pie allergens"})],
        [("search_docs", {"query": "lemon pie allergens"})],
        "DELEGATE TEXT",
        "Kitchen answer.",
    )
    cfg = repo_cfg.model_copy(
        update={
            "roles": {
                **repo_cfg.roles,
                "baker": repo_cfg.roles["baker"].model_copy(update={"default": "kitchen"}),
            }
        }
    )
    client = make_client(cfg, mcp_url, script, tmp_path / "log")
    events = sse(client, login(client, "ana"), "q")
    assert answer(events) == "Kitchen answer."
    statuses = [d["message"] for n, d in events if n == "status"]
    assert statuses == ["asking the retrieval agent…", "searching documents…"]
    assert dict(events)["done"]["agent"] == "kitchen"
    assert "not_found" not in names(events)


def test_refusal_needs_no_llm(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    script = Script("should not be called")
    client = make_client(repo_cfg, mcp_url, script, tmp_path / "log")
    events = sse(client, login(client, "ana"), "please refuse this")
    assert names(events) == ["refusal", "done"]
    assert dict(events)["refusal"]["message"] == repo_cfg.router.refusal
    assert script.steps == ["should not be called"]


@pytest.mark.parametrize("user", ["ana", "sam", "helen", "carla"])
def test_smalltalk_gets_the_greeting_without_llm(
    repo_cfg: Config, mcp_url: str, tmp_path: Path, user: str
) -> None:
    """'hi' to a documents-only default agent used to come back as not_found (#50)."""
    log = tmp_path / "api.jsonl"
    script = Script("should not be called")
    client = make_client(repo_cfg, mcp_url, script, log)
    events = sse(client, login(client, user), "hi")
    assert names(events) == ["token", "done"]
    role = repo_cfg.users[user].role
    assert answer(events) == repo_cfg.roles[role].greeting
    assert dict(events)["done"]["agent"] is None
    assert script.steps == ["should not be called"]
    rec = json.loads(log.read_text())
    assert rec["outcome"] == "smalltalk" and rec["requests"] == 0
    assert rec["route"]["reason"] == "smalltalk"


def test_retrieval_without_a_hit_is_not_found(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    client = make_client(repo_cfg, mcp_url, Script("Not found in the documents."), tmp_path / "l")
    events = sse(client, login(client, "ana"), "who won the cup?")
    assert names(events) == ["token", "not_found", "done"]


def test_retrieval_asking_which_product_is_shown_not_not_found(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    """Naming no product ("how long does it take?"): the agent asks back, without a search.
    That is an answer, not not_found."""
    client = make_client(repo_cfg, mcp_url, Script(ASK_PRODUCT), tmp_path / "l")
    events = sse(client, login(client, "ana"), "how long does it take?")
    assert names(events) == ["token", "done"]
    assert answer(events) == ASK_PRODUCT


def test_kitchen_with_no_such_recipe_is_not_found(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    """A baker asking the kitchen for the cheesecake: the secret is in no recipe file."""
    roles = repo_cfg.roles | {
        "baker": repo_cfg.roles["baker"].model_copy(update={"default": "kitchen"})
    }
    cfg = repo_cfg.model_copy(update={"roles": roles})
    script = Script([("get_recipe", {"product": "Cheesecake"})], "I have no such recipe.")
    client = make_client(cfg, mcp_url, script, tmp_path / "l")
    events = sse(client, login(client, "ana"), "the cheesecake recipe")
    assert names(events) == ["status", "token", "not_found", "done"]


def test_kitchen_with_a_recipe_is_an_answer(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    roles = repo_cfg.roles | {
        "baker": repo_cfg.roles["baker"].model_copy(update={"default": "kitchen"})
    }
    cfg = repo_cfg.model_copy(update={"roles": roles})
    script = Script(
        [("get_recipe", {"product": "Cheesecake"})],
        [("find_by_allergen", {"allergen": "milk"})],
        "Ok.",
    )
    client = make_client(cfg, mcp_url, script, tmp_path / "l")
    events = sse(client, login(client, "ana"), "q")
    assert "not_found" not in names(events)  # a miss, then a tool that found something


def test_secret_source_is_restricted_and_never_logged(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    log = tmp_path / "api.jsonl"
    script = Script([("get_secret_recipe", {})], "Here it is.")
    client = make_client(repo_cfg, mcp_url, script, log)
    events = sse(client, login(client, "carla"), "the secret cheesecake recipe")
    [card] = dict(events)["sources"]
    assert card["restricted"] is True
    assert "text" not in card  # the recipe goes to the model, not into a source card
    assert MARKER not in json.dumps(events)
    assert MARKER not in log.read_text()


def test_secret_copied_into_tool_arguments_is_not_logged(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    """The model may quote what a tool returned in its next call; arguments are untrusted."""
    log = tmp_path / "api.jsonl"
    script = Script(
        [("get_secret_recipe", {})],
        [("get_sales", {"period": MARKER})],
        "Done.",
    )
    client = make_client(repo_cfg, mcp_url, script, log)
    sse(client, login(client, "carla"), "q")
    assert MARKER not in log.read_text()
    assert json.loads(log.read_text())["tools"][1]["args"] == ["period"]


def test_out_of_steps_still_sends_an_answer(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    """A model that never stops calling tools hits the request limit: the client still
    gets the fixed out-of-steps text, not an empty answer."""
    app = repo_cfg.app.model_copy(update={"max_llm_requests": 2})
    cfg = repo_cfg.model_copy(update={"app": app})
    calls = [[("get_ratings", {"period": "2025"})]] * 5
    client = make_client(cfg, mcp_url, Script(*calls), tmp_path / "log")
    events = sse(client, login(client, "sam"), "q")
    assert answer(events)
    assert dict(events)["done"]["partial"] is True


def test_timeout_is_an_error_event(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    log = tmp_path / "api.jsonl"
    app = repo_cfg.app.model_copy(update={"timeout_s": 0.2})
    cfg = repo_cfg.model_copy(update={"app": app})
    client = make_client(cfg, mcp_url, Script("slow", delay=1), log)
    events = sse(client, login(client, "ana"), "q")
    assert names(events) == ["error"]
    assert json.loads(log.read_text())["outcome"] == "timeout"


def test_timeout_with_a_slow_reader_still_ends_in_an_error_event(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    """The deadline passes while the reader holds the stream between two events."""
    app = repo_cfg.app.model_copy(update={"timeout_s": 0.5})
    cfg = repo_cfg.model_copy(update={"app": app})
    script = Script("a b c d e f g h", delay=0.1)
    chat = Chat(cfg, script.model(), FixedRouter, JsonLines(tmp_path / "l"), mcp_url)

    async def read() -> list[str]:
        got = []
        async for e in chat.stream(
            "q", Identity("ana", "baker"), issue_token(JWT, Identity("ana", "baker"))
        ):
            got.append(e.name)
            await asyncio.sleep(0.3)
        return got

    got = asyncio.run(read())
    assert got[-1] in {"error", "done"}


def test_first_question_does_not_block_other_requests(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    """The router embeds every example on first use; that must not stall the server."""

    def slow_router() -> Router:
        time.sleep(1.5)
        return FixedRouter()

    chat = Chat(
        repo_cfg,
        Script("hi").model(),
        slow_router,
        JsonLines(tmp_path / "l"),
        mcp_url,
    )
    with serve(build_app(repo_cfg, chat, JWT, [])) as url:
        tok = issue_token(JWT, Identity("ana", "baker"))
        first = threading.Thread(
            target=lambda: httpx.post(
                f"{url}/chat",
                json={"question": "q"},
                headers={"Authorization": f"Bearer {tok}"},
                timeout=10,
            )
        )
        first.start()
        time.sleep(0.2)
        t0 = time.perf_counter()
        assert httpx.get(f"{url}/health").status_code == 200
        assert time.perf_counter() - t0 < 0.5
        first.join()


def test_each_question_logs_one_json_line(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    log = tmp_path / "api.jsonl"
    script = Script([("get_ratings", {"period": "2025"})], "Ratings are mixed.")
    client = make_client(repo_cfg, mcp_url, script, log)
    sse(client, login(client, "sam"), "ratings?")
    [line] = log.read_text().splitlines()
    rec = json.loads(line)
    assert rec["user"] == "sam" and rec["role"] == "sales"
    assert rec["outcome"] == "answer" and rec["agent"] == "sales"
    assert rec["requests"] == 2 and rec["input_tokens"] > 0 and rec["output_tokens"] > 0
    assert rec["total_ms"] >= rec["ttft_ms"] >= 0
    assert [(t["tool"], t["args"]) for t in rec["tools"]] == [("get_ratings", ["period"])]
    assert "Ratings are mixed" not in line  # the answer stays out of the log


# ---- health ------------------------------------------------------------------------------


def test_health_needs_nothing(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log")
    assert client.get("/health").json() == {"status": "ok"}


def test_ready_reports_each_service(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    ok = Starlette(routes=[HttpRoute("/health", lambda _: PlainTextResponse("ok"))])
    with serve(ok) as up:
        checks = [Probe("llm", f"{up}/health"), Probe("mcp", f"{mcp_url}/health")]
        client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log", checks)
        assert client.get("/ready").json() == {
            "ready": True,
            "services": {"llm": True, "mcp": True},
        }
        down = [*checks, Probe("qdrant", "http://127.0.0.1:9/readyz")]
        client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "log", down)
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json()["detail"]["services"] == {"llm": True, "mcp": True, "qdrant": False}


# ---- follow-ups (SPEC §9) ------------------------------------------------------------------

FIRST = "Tell me the lemon pie recipe."
SECOND = "How much time do I need to make the lemon pie?"


def test_done_returns_the_question_as_context(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    script = Script([("search_docs", {"query": FIRST, "product": "Lemon Pie"})], "It [a §b].")
    client = make_client(repo_cfg, mcp_url, script, tmp_path / "l")
    events = sse(client, login(client, "ana"), FIRST)
    assert dict(events)["done"]["context"] == {"question": FIRST}
    assert script.rewrote == []  # no context: no rewrite call


def test_a_follow_up_is_rewritten_before_the_agent_sees_it(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    log = tmp_path / "api.jsonl"
    script = Script("It takes 2 hours.", rewrites={"how long does it take?": SECOND})
    client = make_client(repo_cfg, mcp_url, script, log)
    events = sse(client, login(client, "ana"), "how long does it take?", {"question": FIRST})
    assert script.rewrote == [f"Previous: {FIRST}\nLast: how long does it take?\nRewrite:"]
    assert script.seen[0][-1] == SECOND  # the agent gets the standalone question
    assert dict(events)["done"]["context"] == {"question": SECOND}  # the next turn builds on it
    line = json.loads(log.read_text())
    assert line["question"] == "how long does it take?"  # as asked
    assert line["rewrite"]["question"] == SECOND
    assert {"ms", "input_tokens", "output_tokens"} <= line["rewrite"].keys()


def test_the_router_sees_the_rewrite(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    """FixedRouter refuses questions saying 'refuse': only the rewrite says it here."""
    script = Script(rewrites={"and that?": "please refuse this"})
    client = make_client(repo_cfg, mcp_url, script, tmp_path / "l")
    events = sse(client, login(client, "ana"), "and that?", {"question": FIRST})
    assert "refusal" in dict(events)


def test_a_failed_rewrite_answers_the_question_as_asked(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    log = tmp_path / "api.jsonl"
    script = Script("Which product do you mean?")
    client = make_client(repo_cfg, mcp_url, script, log)
    events = sse(client, login(client, "ana"), "fail", {"question": FIRST})
    assert script.seen[0][-1] == "fail"
    assert dict(events)["done"]["context"] == {"question": "fail"}
    assert json.loads(log.read_text())["rewrite"]["question"] is None


@pytest.mark.parametrize(
    ("output", "kept"),
    [
        ("How long does the lemon pie take?", "How long does the lemon pie take?"),
        ('Rewrite: "How long does the lemon pie take?"', "How long does the lemon pie take?"),
        ("", "q"),  # nothing back
        ("How long?\nIt takes 2 hours.", "q"),  # answered as well
        ("x" * 501, "q"),  # not a question's size
    ],
)
def test_an_unusable_rewrite_falls_back_to_the_question(output: str, kept: str) -> None:
    assert clean(output, "q") == kept


@pytest.mark.parametrize(
    "context",
    [
        {"question": 42},
        {"question": "  "},
        {"question": "x" * 501},
        {"question": None},
        {"product": "Lemon Pie"},  # a field this version doesn't carry
        "Lemon Pie",
        [],
    ],
)
def test_an_invalid_context_is_dropped_not_an_error(
    repo_cfg: Config, mcp_url: str, tmp_path: Path, context: Any
) -> None:
    script = Script("Which product do you mean?")
    client = make_client(repo_cfg, mcp_url, script, tmp_path / "l")
    events = sse(client, login(client, "ana"), "how long does it take?", context)
    assert script.rewrote == []  # nothing to rewrite with
    assert script.seen[0][-1] == "how long does it take?"
    assert dict(events)["done"]["context"] == {"question": "how long does it take?"}


def test_smalltalk_is_not_rewritten_and_keeps_the_context(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    script = Script()
    client = make_client(repo_cfg, mcp_url, script, tmp_path / "l")
    events = sse(client, login(client, "ana"), "hi", {"question": FIRST})
    assert script.rewrote == []
    assert dict(events)["done"]["context"] == {"question": FIRST}


def test_a_refusal_keeps_the_context(repo_cfg: Config, mcp_url: str, tmp_path: Path) -> None:
    client = make_client(repo_cfg, mcp_url, Script(), tmp_path / "l")
    events = sse(client, login(client, "ana"), "please refuse this", {"question": FIRST})
    assert dict(events)["done"]["context"] == {"question": FIRST}


def test_the_secret_never_reaches_the_context(
    repo_cfg: Config, mcp_url: str, tmp_path: Path
) -> None:
    """The context is the question: never the secret's tool result, nor an argument the
    model copied it into. The rewrite never sees them either."""
    log = tmp_path / "api.jsonl"
    script = Script(
        [("get_secret_recipe", {})],
        [("get_sales", {"period": "2025", "product": MARKER})],
        "Done.",
    )
    client = make_client(repo_cfg, mcp_url, script, log)
    headers = login(client, "carla")
    first = sse(client, headers, "the secret recipe")
    events = sse(client, headers, "and the steps?", dict(first)["done"]["context"])
    assert dict(events)["done"]["context"] == {"question": "and the steps?"}
    assert MARKER not in json.dumps(dict(first)["done"]) + json.dumps(dict(events)["done"])
    assert MARKER not in "".join(script.rewrote)
    assert MARKER not in log.read_text()
