"""Mise, the Streamlit UI (SPEC §10). Run with `bakers ui`.

Theme: .streamlit/config.toml. Every answer comes from the API: the JWT stays in
`st.session_state`, and this server calls the API with httpx (no browser → API calls).

State: `token`, `me`, and `turns`, a list of questions with their folded `Reply`. A turn
whose reply is None is asked on this run; Retry clears a failed reply so it is asked again.
New chat empties `turns` and keeps the login; Log out clears everything. The follow-up
context (SPEC §9) is not kept apart: it is the last answered turn's, so New chat clears it.
"""

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import altair as alt
import pandas as pd
import streamlit as st

from bakers.core.config import Settings
from bakers.ui.client import Api, Reply, Unauthorized

# Image avatars, so they look the same on every OS.
ASSETS = Path(__file__).parent / "assets"
AVATAR_USER = str(ASSETS / "apple-pie.png")
AVATAR_MISE = str(ASSETS / "robot.png")

st.set_page_config(page_title="Mise", page_icon=AVATAR_USER, layout="centered")

CSS = """
<style>
h1, h2, h3 { letter-spacing: -0.01em; }
.mise-tag { font-size: .72rem; color: #8A6A4F; text-transform: uppercase; letter-spacing: .08em; }
.mise-cite { background: #F2E8D9; border-radius: .35rem; padding: 0 .3rem; font-size: .85em;
             color: #9C5A2B; white-space: nowrap; }
.mise-chunk { border-left: 3px solid #E0B589; padding: .2rem .8rem; color: #5A4636;
              font-size: .9rem; white-space: pre-wrap; }
[data-testid="stSidebar"] h1 { color: #F5EBDD; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarImage"]) {
  background: transparent; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { background: #F2E8D9; }
</style>
"""

# Shown on the login page, as this is a demo (config/users.yaml holds only the hashes).
DEMO_USERS = [
    ("ana", "croissant", "baker"),
    ("sam", "receipts", "sales"),
    ("helen", "rota", "hr"),
    ("carla", "cheesecake", "cofounder"),
]
ROLE_LABEL = {"baker": "Baker", "sales": "Sales", "hr": "HR", "cofounder": "Co-founder"}
Color = Literal["red", "orange", "yellow", "blue", "green", "violet", "gray"]
ROLE_COLOR: dict[str, Color] = {
    "baker": "orange",
    "sales": "green",
    "hr": "violet",
    "cofounder": "red",
}
AGENT_BLURB = {
    "retrieval": "Search recipes, guides and policies",
    "kitchen": "Scale recipes, convert units, filter allergens",
    "sales": "Sales, ratings and reports",
    "assistant": "Combine all of the above",
}
COLLECTION_COLOR: dict[str, Color] = {
    "bakery": "orange",
    "hr": "violet",
    "general": "blue",
    "strategy": "red",
}
SOURCE_ICON = {"sales": ":material/table_chart:", "kitchen": ":material/menu_book:"}
QUAD_COLOR = {"star": "#5E7A3A", "fix": "#C9822B", "keep": "#9C5A2B", "review": "#B33A2B"}
CITATION = re.compile(r"\[([^\[\]\n]+?§[^\[\]\n]+?)\]")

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


def answer_html(text: str) -> str:
    """Markdown with the inline [doc_id §section] markers kept as chips. The text comes from
    the model and the documents, so no HTML of its own gets through."""
    safe = text.replace("&", "&amp;").replace("<", "&lt;")
    return CITATION.sub(lambda m: f'<span class="mise-cite">[{m[1]}]</span>', safe)


def render_sources(sources: list[dict[str, Any]]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            if s["kind"] == "docs":
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    head = f"**{s['title']}**" + (f" · {s['section']}" if s.get("section") else "")
                    c1.markdown(
                        f"{head}  \n<span class='mise-tag'>{s['doc_id']}</span>",
                        unsafe_allow_html=True,
                    )
                    with c2:
                        if col := s.get("collection"):
                            st.badge(col, color=COLLECTION_COLOR.get(col, "gray"))
                        if s.get("score") is not None:
                            st.caption(f"score {s['score']:.2f}")
                    if s.get("text"):
                        chunk = s["text"].replace("&", "&amp;").replace("<", "&lt;")
                        st.markdown(
                            f"<div class='mise-chunk'>{chunk}</div>", unsafe_allow_html=True
                        )
            elif s.get("restricted"):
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
    st.markdown(f"<span class='mise-tag'>{a['title']}</span>", unsafe_allow_html=True)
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
    elif r.text:
        st.markdown(answer_html(r.text), unsafe_allow_html=True)
    for a in r.artifacts:
        render_artifact(a)
    if r.partial:
        st.caption(":material/hourglass_bottom: Partial answer: hit the step limit.")
    if r.sources:
        render_sources(r.sources)
    meta = [r.agent.capitalize()] if r.agent else []
    if r.seconds is not None:
        meta.append(f"{r.seconds:.1f} s")
    if r.cached:
        meta.append(":material/bolt: cached")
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


def login_page() -> None:
    st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)
    st.title("Mise")
    st.markdown(
        "<span class='mise-tag'>everything in its place · your bakery's assistant</span>",
        unsafe_allow_html=True,
    )
    with st.form("login"):
        user = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary", use_container_width=True):
            try:
                token = api().login(user.strip().lower(), password)
                st.session_state.me = api().me(token)
            except Unauthorized:
                st.error("Wrong username or password.")
            except Exception:
                st.error("Mise can't reach its kitchen right now. Try again in a moment.")
            else:
                st.session_state.token, st.session_state.turns = token, []
                st.rerun()
    with st.expander("Demo users"):
        st.table(
            pd.DataFrame(
                [{"User": u, "Password": p, "Role": ROLE_LABEL[r]} for u, p, r in DEMO_USERS]
            ).set_index("User")
        )


def greeting() -> str:
    hour = datetime.now().hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 19 else "Good evening"


def chat_page() -> None:
    me = st.session_state.me
    turns: list[Turn] = st.session_state.turns
    with st.sidebar:
        st.title("Mise")
        st.markdown(f"**{me.name}**")
        st.badge(ROLE_LABEL.get(me.role, me.role), color=ROLE_COLOR.get(me.role, "gray"))
        st.markdown("##### What I can help with")
        for a in me.agents:
            st.markdown(f"- {AGENT_BLURB.get(a, a)}")
        st.divider()
        if st.button(
            "New chat",
            icon=":material/add_comment:",
            key="new-chat",
            disabled=not turns,
            use_container_width=True,
        ):
            new_chat()
        if st.button("Log out", icon=":material/logout:", key="logout", use_container_width=True):
            logout()

    if not turns:
        st.markdown(f"### {greeting()}, {me.name}.")
        st.caption("Ask about what's in your documents. Answers show where they came from.")

    for i, t in enumerate(turns):
        with st.chat_message("user", avatar=AVATAR_USER):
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
