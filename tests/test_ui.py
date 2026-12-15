"""Mise's API client, and the app itself in Streamlit's AppTest, both against the real API
app served over HTTP with a scripted model. Asserts what a user sees."""

import os
import re
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest
import streamlit as st
from conftest import serve
from streamlit.testing.v1 import AppTest
from test_api import PASSWORDS, FixedRouter, Script, mcp_url  # noqa: F401 (fixture)
from test_mcp import JWT, deps  # noqa: F401 (fixture)

from bakers.api.app import build_app
from bakers.api.chat import Chat, JsonLines
from bakers.core.config import Config
from bakers.ui.cite import answer_html, number_sources
from bakers.ui.client import UNREACHABLE, Api, Event, Reply, Unauthorized, parse_sse

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]

APP = str(Path(__file__).parent.parent / "src/bakers/ui/app.py")

Steps = list[tuple[str, dict[str, Any]]] | str


@pytest.fixture
def api_url(
    repo_cfg: Config,
    mcp_url: str,  # noqa: F811
    tmp_path: Path,
) -> Iterator[Callable[..., str]]:
    """`api_url(*steps)`: the real API app on a local port, its model scripted by `steps`.
    `api_url.scripts` keeps every script made, for the prompts the model saw."""
    scripts: list[Script] = []
    with ExitStack() as stack:

        def make(*steps: Steps) -> str:
            scripts.append(script := Script(*steps))
            log = JsonLines(tmp_path / "log")
            chat = Chat(repo_cfg, script.model(), FixedRouter, log, mcp_url)
            return stack.enter_context(serve(build_app(repo_cfg, chat, JWT, [])))

        make.scripts = scripts  # ty: ignore[missing-attribute]
        yield make


# ---- client ----------------------------------------------------------------------------


def ask(a: Api, user: str, question: str) -> Reply:
    token = a.login(user, PASSWORDS[user])
    reply = Reply()
    for e in a.chat(token, question):
        reply.add(e)
    return reply


def test_login_and_me(api_url: Callable[..., str], repo_cfg: Config) -> None:
    a = Api.at(api_url())
    me = a.me(a.login("carla", "cheesecake"))
    assert (me.name, me.role) == ("Carla", "cofounder")
    assert me.agents == repo_cfg.roles["cofounder"].agents


@pytest.mark.parametrize("password", ["wrong", "x" * 100])
def test_bad_login_raises(api_url: Callable[..., str], password: str) -> None:
    with pytest.raises(Unauthorized):
        Api.at(api_url()).login("ana", password)


def test_bad_token_raises(api_url: Callable[..., str]) -> None:
    a = Api.at(api_url())
    with pytest.raises(Unauthorized):
        a.me("garbage")
    with pytest.raises(Unauthorized):
        list(a.chat("garbage", "q"))


def test_sales_answer_folds_into_text_table_chart_sources(api_url: Callable[..., str]) -> None:
    url = api_url([("get_sales", {"period": "2025", "group_by": "product"})], "Revenue: 24.50.")
    r = ask(Api.at(url), "sam", "revenue by product?")
    assert (r.state, r.text, r.agent, r.partial) == ("answer", "Revenue: 24.50.", "sales", False)
    assert "| Total | 24.50 |" in r.artifacts[0]["table"]
    assert r.artifacts[0]["charts"][0]["chart"] == "bar"
    assert r.sources[0]["kind"] == "sales"


def test_refusal(api_url: Callable[..., str], repo_cfg: Config) -> None:
    r = ask(Api.at(api_url()), "ana", "refuse this")
    assert (r.state, r.message, r.text) == ("refusal", repo_cfg.router.refusal, "")


def test_unreachable_api_is_an_error_reply() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    a = Api(httpx.Client(base_url="http://api", transport=httpx.MockTransport(down)))
    assert list(a.chat("t", "q")) == [Event("error", {"message": UNREACHABLE})]


def test_server_failure_is_an_error_reply() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(502))
    a = Api(httpx.Client(base_url="http://api", transport=transport))
    assert list(a.chat("t", "q")) == [Event("error", {"message": UNREACHABLE})]


def test_parse_sse_handles_multiline_data_and_a_missing_final_blank() -> None:
    lines = ["event: token", 'data: "a"', "", "event: done", "data: {", 'data: "x": 1}']
    assert list(parse_sse(iter(lines))) == [Event("token", "a"), Event("done", {"x": 1})]


# ---- the app ---------------------------------------------------------------------------


@pytest.fixture
def app_at(api_url: Callable[..., str], monkeypatch: pytest.MonkeyPatch) -> Callable[..., AppTest]:
    """`app_at(*steps)`: the login page, its API answering with `steps`."""

    def make(*steps: Steps) -> AppTest:
        monkeypatch.setenv("BAKERS_API_URL", api_url(*steps))
        st.cache_resource.clear()  # the Api client is cached per process
        return AppTest.from_file(APP, default_timeout=30).run()

    return make


def log_in(at: AppTest, user: str, password: str | None = None) -> AppTest:
    at.text_input[0].input(user)
    at.text_input[1].input(password or PASSWORDS[user])
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def ask_in(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at


def markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_wrong_password_stays_on_login(app_at: Callable[..., AppTest]) -> None:
    at = log_in(app_at(), "ana", "nope")
    assert [e.value for e in at.error] == ["Wrong username or password."]
    assert not at.chat_input


def test_sidebar_shows_user_and_only_the_roles_agents(app_at: Callable[..., AppTest]) -> None:
    at = log_in(app_at(), "ana")
    side = "\n".join(m.value for m in at.sidebar.markdown)
    assert "mise-id-name'>Ana<" in side
    assert "Scale &amp; convert" in side or "Scale & convert" in side
    assert "Sales & ratings" not in side
    assert "Scale the apple pie for 4 people." in [b.label for b in at.button]  # baker's chips
    assert not any("answered on its own" in c.value for c in at.caption)  # follow-ups work


def test_docs_answer_numbers_citations_and_shows_source_cards(
    app_at: Callable[..., AppTest],
) -> None:
    at = app_at([("search_docs", {"query": "fire"})], "Leave by the exit [x §y].")
    ask_in(log_in(at, "helen"), "fire plan?")
    assert re.search(r'exit<sup class="mise-cite" title="[^"]*">1</sup>\.', markdown(at))
    assert "[x §y]" not in markdown(at)
    assert at.expander[-1].label.startswith("Sources (")


def test_citation_numbers_follow_the_answer_then_the_rest() -> None:
    sources = [
        {"kind": "docs", "doc_id": "f1", "section": "Intro"},
        {"kind": "docs", "doc_id": "f2", "section": "Allergens"},
        {"kind": "sales", "title": "Sales"},
    ]
    text = "Eggs [f2 §allergens]. See [f9 §x] and again [f2 §Allergens]."
    assert number_sources(text, sources) == {"f2 §allergens": 1, "f9 §x": 2, "f1 §intro": 3}
    html = answer_html(text, number_sources(text, sources), {"f2 §allergens": "Pie · Allergens"})
    assert html.startswith('Eggs<sup class="mise-cite" title="Pie · Allergens">1</sup>.')


def test_empty_submit_is_a_field_check_not_an_api_call(app_at: Callable[..., AppTest]) -> None:
    at = app_at()
    at.button[0].click().run()
    assert [e.value for e in at.error] == ["Enter a username."]


def test_demo_role_card_logs_in_with_one_click(app_at: Callable[..., AppTest]) -> None:
    at = app_at()
    at.button(key="demo-carla").click().run()
    assert not at.exception, at.exception
    assert at.session_state.me.role == "cofounder"


def test_suggestion_chip_asks_the_question(app_at: Callable[..., AppTest]) -> None:
    at = log_in(app_at("Here it is."), "sam")
    at.button(key="suggest-0").click().run()
    assert not at.exception, at.exception
    assert "Give me a sales report for 2024." in markdown(at)
    assert "Here it is." in markdown(at)


def test_sales_answer_shows_table_and_chart(app_at: Callable[..., AppTest]) -> None:
    at = app_at([("get_sales", {"period": "2025", "group_by": "product"})], "Done.")
    ask_in(log_in(at, "sam"), "revenue by product?")
    assert "| Total | 24.50 |" in markdown(at)
    assert at.get("vega_lite_chart")  # the bar chart


def test_refusal_is_an_amber_box(app_at: Callable[..., AppTest], repo_cfg: Config) -> None:
    at = ask_in(log_in(app_at(), "ana"), "refuse this")
    assert [w.value for w in at.warning] == [repo_cfg.router.refusal]


def test_model_html_is_shown_as_text(app_at: Callable[..., AppTest]) -> None:
    at = ask_in(log_in(app_at("<img src=x onerror=alert(1)> hi"), "sam"), "q")
    assert "<img" not in markdown(at)
    assert "&lt;img" in markdown(at)


def test_logout_returns_to_login(app_at: Callable[..., AppTest]) -> None:
    at = log_in(app_at(), "ana")
    at.button(key="logout").click().run()
    assert not at.chat_input
    assert at.text_input


def test_new_chat_clears_the_turns_and_keeps_the_login(app_at: Callable[..., AppTest]) -> None:
    at = log_in(app_at("First answer."), "sam")
    assert at.button(key="new-chat").disabled  # nothing to clear yet
    ask_in(at, "q")
    assert "First answer." in markdown(at)

    at.button(key="new-chat").click().run()
    assert not at.exception, at.exception
    assert "First answer." not in markdown(at)
    assert "What do the numbers say, Sam?" in markdown(at)  # the empty state is back
    assert at.chat_input  # still logged in
    assert at.session_state.token


def test_api_down_is_a_red_box_with_retry(
    app_at: Callable[..., AppTest], monkeypatch: pytest.MonkeyPatch
) -> None:
    at = log_in(app_at("Back up."), "sam")
    up = os.environ["BAKERS_API_URL"]
    monkeypatch.setenv("BAKERS_API_URL", "http://127.0.0.1:9")  # nothing listens there
    st.cache_resource.clear()
    ask_in(at, "q")
    assert [e.value for e in at.error] == [UNREACHABLE]
    assert at.button(key="retry-0")

    monkeypatch.setenv("BAKERS_API_URL", up)  # the API is back
    st.cache_resource.clear()
    at.button(key="retry-0").click().run()
    assert not at.error
    assert "Back up." in markdown(at)


def test_client_sends_the_context_and_reads_it_back(api_url: Callable[..., str]) -> None:
    a = Api.at(api_url("It takes 2 hours."))
    token = a.login("ana", PASSWORDS["ana"])
    reply = Reply()
    for e in a.chat(token, "how long does it take?", {"question": "the lemon pie recipe"}):
        reply.add(e)
    assert reply.context == {"question": "how long does it take?"}  # Script copies it
    script = api_url.scripts[-1]  # ty: ignore[missing-attribute]
    assert script.rewrote == [
        "Previous: the lemon pie recipe\nLast: how long does it take?\nRewrite:"
    ]


def test_follow_up_carries_the_context_until_new_chat(
    app_at: Callable[..., AppTest], api_url: Callable[..., str]
) -> None:
    at = app_at(
        [("search_docs", {"query": "lemon pie recipe"})],
        "The lemon pie [a §b].",
        "It takes 2 hours.",
        "Which product do you mean?",
    )
    ask_in(log_in(at, "ana"), "tell me the lemon pie recipe")
    ask_in(at, "how long does it take?")
    at.button(key="new-chat").click().run()
    ask_in(at, "how long does it take?")
    script = api_url.scripts[-1]  # ty: ignore[missing-attribute]
    assert script.rewrote == [  # the second question only: New chat dropped the context
        "Previous: tell me the lemon pie recipe\nLast: how long does it take?\nRewrite:"
    ]


def test_answer_caption_shows_agent_and_time(app_at: Callable[..., AppTest]) -> None:
    at = ask_in(log_in(app_at("Hello."), "sam"), "q")
    assert any(re.fullmatch(r"Sales · \d+\.\d s", c.value) for c in at.caption), at.caption
