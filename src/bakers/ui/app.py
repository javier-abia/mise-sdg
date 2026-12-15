"""Mise, the Streamlit UI (SPEC §10). Run with `bakers ui`.

Theme: .streamlit/config.toml. Every answer comes from the API: the JWT stays in
`st.session_state`, and this server calls the API with httpx (no browser → API calls).

State: `token`, `me`, and `turns`, a list of questions with their folded `Reply`. A turn
whose reply is None is asked on this run; Retry clears a failed reply so it is asked again.
New chat empties `turns` and keeps the login; Log out clears everything. The follow-up
context (SPEC §9) is not kept apart: it is the last answered turn's, so New chat clears it.
"""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Literal

import altair as alt
import pandas as pd
import streamlit as st

from bakers.core.config import Settings
from bakers.ui.cite import answer_html, cite_key, number_sources
from bakers.ui.client import Api, Me, Reply, Unauthorized

# Image avatars, so they look the same on every OS. Mise is a Fraunces "M" on crust brown;
# the user has none: their messages are right-aligned bubbles (CSS below).
ASSETS = Path(__file__).parent / "assets"
AVATAR_MISE = str(ASSETS / "mise.png")

st.set_page_config(page_title="Mise", page_icon=AVATAR_MISE, layout="centered")

CSS = """
<style>
h1, h2, h3 { letter-spacing: -0.01em; }
.mise-serif { font-family: Fraunces, serif; }
.mise-cite { font-size: .72em; font-weight: 600; color: #9C5A2B; background: #F2E8D9;
             border-radius: .6rem; padding: 0 .32rem; margin-left: .12rem; cursor: help; }
.mise-chunk { border-left: 3px solid #E0B589; padding: .2rem .8rem; color: #5A4636;
              font-size: .9rem; white-space: pre-wrap; }
.mise-src { display: flex; align-items: baseline; gap: .55rem; }
.mise-src-n { flex: none; width: 1.35rem; height: 1.35rem; border-radius: 50%; background: #9C5A2B;
              color: #FBF6EE; font-size: .75rem; font-weight: 600; display: inline-flex;
              align-items: center; justify-content: center; }
.mise-src-meta { color: #8A6A4F; font-size: .8rem; }

/* Buttons: no dark "stuck" look after a click (#6). */
button[data-testid^="stBaseButton-primary"]:focus:not(:hover),
button[data-testid^="stBaseButton-primary"]:focus-visible:not(:hover) {
  background-color: #9C5A2B; border-color: #9C5A2B; color: #FBF6EE; }
button[data-testid^="stBaseButton-secondary"]:focus:not(:hover) {
  border-color: #E3D5C0; color: inherit; }

/* Chat: user on the right in a flour bubble, Mise as plain text on cream (#16). */
[data-testid="stChatMessage"] { background: transparent; padding: .25rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  flex-direction: row-reverse; }
[data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
  [data-testid="stChatMessageContent"] {
  flex: 0 1 auto; margin: 0 0 0 auto !important; max-width: 80%; background: #F2E8D9;
  border-radius: 1rem 1rem .25rem 1rem; padding: .55rem .95rem; overflow: visible; }

/* Sidebar (#10-#15). */
[data-testid="stSidebar"] .mise-brand { font-family: Fraunces, serif; font-size: 1.45rem;
  font-weight: 600; color: #F5EBDD; margin: 0; }
.mise-id { display: flex; align-items: center; gap: .7rem; }
.mise-avatar { width: 2.3rem; height: 2.3rem; border-radius: 50%; background: #E0B589;
  color: #2E2219; font-family: Fraunces, serif; font-weight: 600; font-size: 1.05rem;
  display: flex; align-items: center; justify-content: center; flex: none; }
.mise-id-name { font-weight: 600; color: #F5EBDD; line-height: 1.2; }
.mise-id-role { font-size: .8rem; color: #E0B589; line-height: 1.2; }
.mise-label { font-size: .75rem; font-weight: 500; color: #B8A48A; margin: 1rem 0 .45rem; }
.mise-tags { display: flex; flex-wrap: wrap; gap: .35rem; }
.mise-tags span { border: 1px solid #5A4636; border-radius: 1rem; padding: .1rem .6rem;
  font-size: .78rem; color: #F5EBDD; }
.mise-history { font-size: .85rem; color: #D9CBB8; border-left: 2px solid #4A3828;
  padding: .15rem 0 .15rem .65rem; margin-bottom: .35rem; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.mise-history.current { border-left-color: #E0B589; color: #F5EBDD; }

/* Empty chat: heading, input in the middle, suggestions under it (#7, #9). */
.mise-hello { font-family: Fraunces, serif; font-size: 2rem; font-weight: 600; text-align: center;
  margin: 22vh 0 .25rem; color: #2E2219; line-height: 1.2; }
.mise-hello-sub { text-align: center; color: #8A6A4F; margin-bottom: 1.2rem; }
.st-key-suggestions button { border-radius: 1.2rem; background: #FBF6EE; font-size: .88rem;
  padding: .3rem .9rem; min-height: 0; }
.st-key-suggestions button:hover { background: #F2E8D9; }
</style>
"""

LOGIN_CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 980px; padding-top: 9vh; }
.mise-logo { font-family: Fraunces, serif; font-size: 4.2rem; font-weight: 700; color: #2E2219;
  line-height: 1; margin: 0; letter-spacing: -.02em; }
.mise-tagline { font-family: Fraunces, serif; font-style: italic; font-size: 1.35rem;
  color: #9C5A2B; margin: .35rem 0 1.1rem; }
.mise-pitch { color: #5A4636; font-size: 1.02rem; max-width: 24rem; margin-bottom: 1.8rem; }
.mise-card { background: #FFFDF8; border: 1px solid #E3D5C0; border-radius: .4rem;
  padding: 1rem 1.3rem 1.1rem; max-width: 22rem; transform: rotate(-1.6deg);
  box-shadow: 0 10px 24px -14px rgba(46,34,25,.45);
  background-image: repeating-linear-gradient(transparent 0 1.67rem, #EADCC6 1.67rem 1.72rem);
  background-position: 0 2.6rem; }
.mise-card h4 { font-family: Fraunces, serif; font-style: italic; font-weight: 600;
  color: #B33A2B; margin: 0 0 .55rem; padding: 0; font-size: 1.1rem; }
.mise-card div { font-family: Fraunces, serif; color: #2E2219; line-height: 1.72rem;
  font-size: .98rem; }
.mise-card div span { color: #9C5A2B; display: inline-block; min-width: 4.3rem; }
.mise-card .src { font-family: Inter, sans-serif; font-size: .72rem; color: #8A6A4F; }
.mise-card .src b { color: #9C5A2B; }
.st-key-login [data-testid="stForm"] { border: none; padding: 0; }
.mise-or { color: #8A6A4F; font-size: .85rem; margin: 1.4rem 0 .5rem; }
.st-key-demo button { justify-content: flex-start; text-align: left; height: 100%; }
.st-key-demo button p { font-size: .9rem; }
</style>
"""

# The recipe card on the login page: an ingredient list, cited the way answers are.
LOGIN_CARD = """
<div class="mise-card">
  <h4>Lemon pie · pastry</h4>
  <div><span>250 g</span>plain flour</div>
  <div><span>125 g</span>cold unsalted butter</div>
  <div><span>50 g</span>icing sugar</div>
  <div><span>1</span>large egg yolk</div>
  <div class="src">Source <b>¹</b> Lemon Pie · Ingredients</div>
</div>
"""

# Shown on the login page, as this is a demo (config/users.yaml holds only the hashes).
DEMO_USERS = [
    ("ana", "croissant", "baker"),
    ("sam", "receipts", "sales"),
    ("helen", "rota", "hr"),
    ("carla", "cheesecake", "cofounder"),
]
ROLE_LABEL = {"baker": "Baker", "sales": "Sales", "hr": "HR", "cofounder": "Co-founder"}
ROLE_ICON = {
    "baker": ":material/bakery_dining:",
    "sales": ":material/monitoring:",
    "hr": ":material/badge:",
    "cofounder": ":material/storefront:",
}
ROLE_BLURB = {
    "baker": "Recipes & allergens",
    "sales": "Revenue & ratings",
    "hr": "Policies & safety",
    "cofounder": "All of it, + strategy",
}
# The empty chat's heading and its suggested questions (from eval/questions.yaml).
HELLO = {
    "baker": "What are we baking today, {name}?",
    "sales": "What do the numbers say, {name}?",
    "hr": "What can I look up for you, {name}?",
    "cofounder": "Where shall we look today, {name}?",
}
SUGGESTIONS = {
    "baker": [
        "Scale the apple pie for 4 people.",
        "What allergens does the lemon pie contain?",
        "Which recipes are safe for someone with a nut allergy?",
        "How long do the croissants need to proof?",
    ],
    "sales": [
        "Give me a sales report for 2024.",
        "How do this year's sales compare with last year?",
        "Which product has the best customer rating this year?",
        "What share of 2024 orders were paid in cash?",
    ],
    "hr": [
        "How many vacation days do full-time employees get?",
        "What is the dress code for the sales department?",
        "What if an employee gets sick during their vacation?",
        "What should I do first if I discover a fire?",
    ],
    "cofounder": [
        "Which new products does the virality report propose?",
        "Which products are in the fix quadrant for 2024?",
        "Why did the Basque cheesecake go viral?",
        "Scale the croissants to 28 pieces.",
    ],
}
# Sidebar capability tags; "assistant" combines the others, so it goes last.
AGENT_TAG = {
    "retrieval": "Search documents",
    "kitchen": "Scale & convert",
    "sales": "Sales & ratings",
    "assistant": "Combine them",
}
Color = Literal["red", "orange", "yellow", "blue", "green", "violet", "gray"]
COLLECTION_COLOR: dict[str, Color] = {
    "bakery": "orange",
    "hr": "violet",
    "general": "blue",
    "strategy": "red",
}
SOURCE_ICON = {"sales": ":material/table_chart:", "kitchen": ":material/menu_book:"}
QUAD_COLOR = {"star": "#5E7A3A", "fix": "#C9822B", "keep": "#9C5A2B", "review": "#B33A2B"}

NOT_FOUND = ":material/search_off: I couldn't find that in your documents."


@dataclass
class Turn:
    question: str
    reply: Reply | None = None  # None: not asked yet


@st.cache_resource
def api() -> Api:
    return Api.at(Settings().api_url)


def logout() -> None:
    st.session_state.clear()
    st.rerun()


def carried(turns: list[Turn]) -> dict[str, Any] | None:
    """The context to send with the next question: the last `done`'s. A failed answer has
    none, so the one before it carries on."""
    return next(
        (t.reply.context for t in reversed(turns) if t.reply and t.reply.context is not None), None
    )


def new_chat() -> None:
    """Drop the turns, keep the token and the user."""
    st.session_state.turns = []
    st.rerun()


# ---- answers -------------------------------------------------------------------------------


def source_title(s: dict[str, Any]) -> str:
    return s["title"] + (f" · {s['section']}" if s.get("section") else "")


def render_sources(sources: list[dict[str, Any]], numbers: dict[str, int]) -> None:
    docs = sorted(
        (s for s in sources if s["kind"] == "docs"),
        key=lambda s: numbers.get(cite_key(s["doc_id"], s.get("section")), 999),
    )
    others = [s for s in sources if s["kind"] != "docs"]
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:"):
        for s in docs:
            n = numbers.get(cite_key(s["doc_id"], s.get("section")), "·")
            meta = " · ".join(
                x
                for x in (
                    s.get("collection"),
                    f"relevance {s['score']:.2f}" if s.get("score") is not None else None,
                )
                if x
            )
            head = (
                f"<div class='mise-src'><span class='mise-src-n'>{n}</span>"
                f"<span><b>{escape(source_title(s))}</b>"
                f"<span class='mise-src-meta' title='{escape(meta, quote=True)}'>"
                f" · {escape(s.get('collection') or '')}</span></span></div>"
            )
            with st.container(border=True):
                st.markdown(head, unsafe_allow_html=True)
                if s.get("text"):
                    chunk = s["text"].replace("&", "&amp;").replace("<", "&lt;")
                    st.markdown(f"<div class='mise-chunk'>{chunk}</div>", unsafe_allow_html=True)
        for s in others:
            if s.get("restricted"):
                st.badge("Restricted", icon=":material/lock:", color="red")
                st.markdown(f"**{s['title']}**  \n`get_secret_recipe` · access is audit-logged")
            else:
                ref = f" · `{s['doc_id']}`" if s.get("doc_id") else ""
                st.markdown(f"{SOURCE_ICON.get(s['kind'], '')} {s['title']}{ref}")


def chart(df: pd.DataFrame) -> Any:
    """`alt.Chart`, untyped: altair's mark_* methods are generated and type checkers lose them."""
    return alt.Chart(df)


def quadrant_chart(c: dict[str, Any]) -> alt.LayerChart:
    """Rating × revenue with dashed cut-offs, corner names and a label on every dot."""
    df = pd.DataFrame(c["data"]).dropna(subset=[c["x"], c["y"]])
    x_max = max(df[c["x"]].max(), c["x_cut"] or 0) * 1.15
    x = alt.X(f"{c['x']}:Q", scale=alt.Scale(domain=[0, x_max]), title="Revenue →")
    y = alt.Y(
        f"{c['y']}:Q",
        scale=alt.Scale(domain=[0.4, 5.9]),
        title="Avg rating →",
        axis=alt.Axis(values=[1, 2, 3, 4, 5]),
    )
    color = alt.Color(
        "quadrant:N",
        legend=None,
        scale=alt.Scale(domain=list(QUAD_COLOR), range=list(QUAD_COLOR.values())),
    )
    base = chart(df)
    label = c.get("label") or "product"
    dots = base.mark_circle(size=140, opacity=0.9).encode(
        x=x, y=y, color=color, tooltip=[label, c["x"], c["y"], "quadrant"]
    )
    names = base.mark_text(align="left", dx=9, dy=-7, fontSize=12, color="#2E2219").encode(
        x=x, y=y, text=f"{label}:N"
    )
    rule = chart(pd.DataFrame({"v": [c["x_cut"]], "w": [c["y_cut"]]}))
    rules = rule.mark_rule(strokeDash=[4, 4], color="#B8A48A").encode(x="v:Q") + rule.mark_rule(
        strokeDash=[4, 4], color="#B8A48A"
    ).encode(y="w:Q")
    corners = pd.DataFrame(
        {
            "x": [x_max * 0.02, x_max * 0.98, x_max * 0.02, x_max * 0.98],
            "y": [5.7, 5.7, 0.6, 0.6],
            "label": [
                "KEEP · liked, sells little",
                "STAR · liked, sells a lot",
                "REVIEW · disliked, sells little",
                "FIX · disliked, sells a lot",
            ],
            "align": ["left", "right", "left", "right"],
            "quadrant": ["keep", "star", "review", "fix"],
        }
    )
    left, right = (
        chart(corners)
        .transform_filter(alt.datum.align == side)
        .mark_text(fontSize=11, fontWeight="bold", opacity=0.75, align=side)
        .encode(x="x:Q", y="y:Q", text="label:N", color=color)
        for side in ("left", "right")
    )
    return (rules + left + right + dots + names).properties(height=340)


CHART_TAB = {"line": "Revenue by month", "quadrant": "Rating × revenue", "bar": "Chart"}


def render_chart(c: dict[str, Any]) -> None:
    if not c["data"]:
        return
    if c["chart"] == "quadrant":
        st.altair_chart(quadrant_chart(c), use_container_width=True)
        st.caption("Each dot is a product. Right = sells more, up = customers like it more.")
        return
    df = pd.DataFrame(c["data"])
    draw = st.line_chart if c["chart"] == "line" else st.bar_chart
    draw(df, x=c["x"], y=c["y"], x_label="", y_label=c["y"].replace("_", " "), height=260)


def render_artifact(a: dict[str, Any]) -> None:
    st.markdown(f"#### {a['title']}")
    st.markdown(a["table"])
    charts = [c for c in a.get("charts", []) if c["data"]]
    if len(charts) == 1:
        render_chart(charts[0])
    elif charts:
        for tab, c in zip(st.tabs([CHART_TAB[c["chart"]] for c in charts]), charts, strict=True):
            with tab:
                render_chart(c)


def render_reply(r: Reply, retry_key: str | None = None) -> None:
    if r.state == "refusal":
        st.warning(r.message, icon=":material/block:")
        return
    if r.state == "error":
        st.error(r.message, icon=":material/error:")
        if retry_key and st.button("Retry", icon=":material/refresh:", key=retry_key):
            st.session_state.turns[-1].reply = None
            st.rerun()
        return
    if r.state == "not_found":
        with st.container(border=True):
            st.markdown(NOT_FOUND)
    numbers = number_sources(r.text, r.sources)
    titles = {
        cite_key(s["doc_id"], s.get("section")): source_title(s)
        for s in r.sources
        if s["kind"] == "docs"
    }
    if r.state == "answer" and r.text:
        st.markdown(answer_html(r.text, numbers, titles), unsafe_allow_html=True)
    for a in r.artifacts:
        render_artifact(a)
    if r.partial:
        st.caption(":material/hourglass_bottom: Partial answer: hit the step limit.")
    if r.sources:
        render_sources(r.sources, numbers)
    meta = [r.agent.capitalize()] if r.agent else []
    if r.seconds is not None:
        meta.append(f"{r.seconds:.1f} s")
    if meta:
        st.caption(" · ".join(meta))


def ask(turn: Turn) -> None:
    """Stream one answer: status line until the first token, then the text. The full reply
    (citations, tables, sources) renders on the rerun."""
    reply = Reply()
    start = time.monotonic()
    slot = st.empty()
    status = slot.status("Thinking…", expanded=False)

    def tokens() -> Iterator[str]:
        context = carried(st.session_state.turns)
        for e in api().chat(st.session_state.token, turn.question, context):
            reply.add(e)
            if e.name == "done":
                reply.seconds = time.monotonic() - start
            if e.name == "status":
                status.update(label=e.data["message"].capitalize())
            elif e.name == "token":
                slot.empty()
                yield e.data

    try:
        st.write_stream(tokens())
    except Unauthorized:
        logout()
    turn.reply = reply
    st.rerun()


# ---- pages ---------------------------------------------------------------------------------


def log_in(user: str, password: str) -> None:
    """Log in, or show why not; reruns into the chat on success."""
    try:
        token = api().login(user.strip().lower(), password)
        st.session_state.me = api().me(token)
    except Unauthorized:
        st.session_state.login_error = "Wrong username or password."
    except Exception:
        st.session_state.login_error = (
            "Mise can't reach its kitchen right now. Try again in a moment."
        )
    else:
        st.session_state.token, st.session_state.turns = token, []
        st.session_state.pop("login_error", None)
        st.rerun()


def login_page() -> None:
    st.markdown(LOGIN_CSS, unsafe_allow_html=True)
    brand, form = st.columns([1.15, 1], gap="large")
    with brand:
        st.markdown(
            "<div class='mise-logo'>Mise</div>"
            "<div class='mise-tagline'>Everything in its place.</div>"
            "<div class='mise-pitch'>Ask your recipes, sales and policies. "
            "Every answer cites its source, and you only see what your role allows.</div>"
            + LOGIN_CARD,
            unsafe_allow_html=True,
        )
    with form:
        st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
        with st.container(key="login"), st.form("login", border=False):
            user = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary", use_container_width=True):
                if not user.strip() or not password:
                    st.session_state.login_error = (
                        "Enter a username." if not user.strip() else "Enter your password."
                    )
                else:
                    log_in(user, password)
        if err := st.session_state.get("login_error"):
            st.error(err, icon=":material/error:")
        st.markdown("<div class='mise-or'>Or try a demo role</div>", unsafe_allow_html=True)
        with st.container(key="demo"):
            rows = [st.columns(2), st.columns(2)]
            for i, (u, p, role) in enumerate(DEMO_USERS):
                label = f"**{u.capitalize()}** · {ROLE_LABEL[role]}  \n{ROLE_BLURB[role]}"
                if rows[i // 2][i % 2].button(
                    label, icon=ROLE_ICON[role], key=f"demo-{u}", use_container_width=True
                ):
                    log_in(u, p)


def initials(name: str) -> str:
    return "".join(w[0] for w in name.split()[:2]).upper() or "?"


def sidebar(me: Me, turns: list[Turn]) -> None:
    with st.sidebar:
        st.markdown("<div class='mise-brand'>Mise</div>", unsafe_allow_html=True)
        if st.button(
            "New chat",
            icon=":material/edit_square:",
            key="new-chat",
            type="primary",
            disabled=not turns,
            use_container_width=True,
        ):
            new_chat()
        if turns:
            st.markdown("<div class='mise-label'>This chat</div>", unsafe_allow_html=True)
            st.markdown(
                "".join(
                    f"<div class='mise-history{' current' if i == len(turns) - 1 else ''}'"
                    f" title='{escape(t.question, quote=True)}'>{escape(t.question)}</div>"
                    for i, t in enumerate(turns)
                ),
                unsafe_allow_html=True,
            )
        st.markdown("<div class='mise-label'>I can help with</div>", unsafe_allow_html=True)
        tags = sorted(me.agents, key=lambda a: a == "assistant")  # "combine" goes last
        st.markdown(
            "<div class='mise-tags'>"
            + "".join(f"<span>{AGENT_TAG.get(a, a)}</span>" for a in tags)
            + "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
        st.divider()
        who, out = st.columns([5, 1], vertical_alignment="center")
        who.markdown(
            f"<div class='mise-id'><div class='mise-avatar'>{escape(initials(me.name))}</div>"
            f"<div><div class='mise-id-name'>{escape(me.name)}</div>"
            f"<div class='mise-id-role'>{ROLE_LABEL.get(me.role, me.role)}</div></div></div>",
            unsafe_allow_html=True,
        )
        if out.button("", icon=":material/logout:", key="logout", help="Log out", type="tertiary"):
            logout()


def empty_state(me: Me, turns: list[Turn]) -> None:
    """No turns yet: a heading, the input in the middle, and this role's suggestions."""
    hello = HELLO.get(me.role, "What can I help with, {name}?").format(name=me.name)
    st.markdown(
        f"<div class='mise-hello'>{escape(hello)}</div>"
        "<div class='mise-hello-sub'>Answers cite the documents and data they came from.</div>",
        unsafe_allow_html=True,
    )
    with st.container():  # nested, so the input stays here instead of at the bottom
        question = st.chat_input("Ask Mise…", key="first-question")
    with st.container(key="suggestions", horizontal=True, horizontal_alignment="center"):
        for i, q in enumerate(SUGGESTIONS.get(me.role, [])):
            if st.button(q, key=f"suggest-{i}"):
                question = q
    if question and question.strip():
        turns.append(Turn(question.strip()))
        st.rerun()


def chat_page() -> None:
    me = st.session_state.me
    turns: list[Turn] = st.session_state.turns
    sidebar(me, turns)

    if not turns:
        empty_state(me, turns)
        return

    for i, t in enumerate(turns):
        with st.chat_message("user"):
            st.markdown(t.question)
        with st.chat_message("assistant", avatar=AVATAR_MISE):
            if t.reply is None:
                ask(t)
            else:
                last = i == len(turns) - 1
                render_reply(t.reply, retry_key=f"retry-{i}" if last else None)

    with st.bottom:
        question = st.chat_input("Ask Mise…")
    if question and question.strip():
        turns.append(Turn(question.strip()))
        st.rerun()


st.markdown(CSS, unsafe_allow_html=True)
if "token" not in st.session_state:
    login_page()
else:
    chat_page()
