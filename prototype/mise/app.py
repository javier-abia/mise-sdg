"""Mise: throwaway look prototype (session 6).

No backend: canned answers stand in for the SSE events
(status, token, sources, artifact, not_found, refusal, done, error).
Picks a scenario from keywords in the question. Delete after the look is settled.
Numbers are illustrative only.
"""

import time

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mise", page_icon="🥐", layout="centered")

CSS = """
<style>
h1, h2, h3 { letter-spacing: -0.01em; }
.mise-tag { font-size: .72rem; color: #8A6A4F; text-transform: uppercase; letter-spacing: .08em; }
.mise-cite { background: #F2E8D9; border-radius: .35rem; padding: 0 .3rem; font-size: .85em; color: #9C5A2B; white-space: nowrap; }
.mise-chunk { border-left: 3px solid #E0B589; padding: .2rem .8rem; color: #5A4636; font-size: .9rem; }
[data-testid="stSidebar"] h1 { color: #F5EBDD; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarCustom"]) { background: transparent; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { background: #F2E8D9; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

USERS = {
    "ana": ("Ana", "baker", ["retrieval", "kitchen"]),
    "sam": ("Sam", "sales", ["sales"]),
    "helen": ("Helen", "hr", ["retrieval"]),
    "carla": ("Carla", "cofounder", ["assistant", "retrieval", "sales", "kitchen"]),
}
ROLE_LABEL = {"baker": "Baker", "sales": "Sales", "hr": "HR", "cofounder": "Co-founder"}
ROLE_COLOR = {"baker": "orange", "sales": "green", "hr": "violet", "cofounder": "red"}
AGENT_BLURB = {
    "retrieval": "Search recipes and guides",
    "kitchen": "Scale recipes, convert units, filter allergens",
    "sales": "Sales, ratings and reports",
    "assistant": "Combine all of the above",
}
COLLECTION_COLOR = {"bakery": "orange", "hr": "violet", "general": "blue", "strategy": "red"}


def cite(ref: str) -> str:
    return f'<span class="mise-cite">[{ref}]</span>'


# ---------- canned scenarios (stand-ins for SSE events) ----------

def scenario(question: str, role: str) -> dict:
    q = question.lower()
    if "error" in q:
        return {"state": "error", "status": ["Thinking…"]}
    if "secret" in q or "cheesecake" in q:
        if role != "cofounder":
            return {"state": "refusal", "status": ["Checking what you can access…"]}
        return {
            "state": "answer", "agent": "assistant",
            "status": ["Opening the restricted recipe…"],
            "text": "The signature cheesecake uses a 3-stage bake. "
                    "(Prototype: real content is never shown here.) " + cite("SECRET §Method"),
            "sources": [{"kind": "restricted", "title": "SDG Signature Cheesecake", "line": "get_secret_recipe() · audit logged"}],
        }
    if "allergen" in q or "nut" in q:
        return {
            "state": "answer", "agent": "retrieval",
            "status": ["Searching recipes…", "Reranking 20 chunks…"],
            "text": "The Dubai cookies **contain tree nuts (pistachio)**, gluten, milk and eggs "
                    + cite("file_026 §Allergen information")
                    + ". They may contain sesame from the tahini-based filling "
                    + cite("file_026 §Ingredients") + ".",
            "sources": [
                {"kind": "chunk", "doc": "file_026", "title": "Dubai Chocolate Cookies", "section": "Allergen information",
                 "collection": "bakery", "score": 0.91,
                 "text": "Dubai Chocolate Cookies — Allergen information: Contains: Tree nuts (pistachio), Gluten (wheat), Milk, Eggs. May contain: Sesame."},
                {"kind": "chunk", "doc": "file_026", "title": "Dubai Chocolate Cookies", "section": "Ingredients",
                 "collection": "bakery", "score": 0.74,
                 "text": "Dubai Chocolate Cookies — Ingredients: 200 g pistachio cream, 100 g kataifi pastry, 2 tbsp tahini…"},
            ],
        }
    if "people" in q or "scale" in q or "grams" in q:
        table = pd.DataFrame({
            "Ingredient": ["Plain flour", "Cold butter", "Caster sugar", "Lemons (juice + zest)", "Eggs"],
            "Original (8)": ["250 g", "125 g", "200 g", "4", "4"],
            "Scaled (12)": ["375 g", "188 g", "300 g", "6", "6"],
        })
        return {
            "state": "answer", "agent": "kitchen",
            "status": ["Loading the lemon pie recipe…", "Scaling 8 → 12…"],
            "text": "Here's the lemon pie for 12. The recipe makes 8, so everything is ×1.5. "
                    "Round the eggs up if yours are small.",
            "artifact": {"type": "table", "data": table},
            "sources": [{"kind": "tool", "line": "recipe JSON file_002 → scale_recipe(servings=12)"}],
        }
    if "report" in q:
        months = pd.date_range("2024-07-01", "2025-06-01", freq="MS")
        rev = [820, 790, 860, 910, 880, 1040, 760, 830, 950, 990, 1020, 540]
        line = pd.DataFrame({"Revenue (€)": rev}, index=months.strftime("%Y-%m"))
        quad = pd.DataFrame({
            "Product": ["Cheesecake", "Lemon Pie", "Brownie", "Ice Cream", "Hot Chocolate", "Croissant", "Lemonade"],
            "Revenue (k€)": [15.0, 14.4, 10.2, 8.0, 6.6, 3.5, 2.0],
            "Avg rating": [5.0, 4.3, 4.1, 5.0, 3.8, 4.2, 1.4],
            "Quadrant": ["star", "star", "star", "keep", "review", "keep", "review"],
        })
        kpis = pd.DataFrame({
            "Product": quad["Product"], "Revenue (€)": [3120, 2890, 1980, 1710, 1150, 690, 310],
            "Units": [412, 520, 610, 480, 530, 380, 190], "YoY": ["+18%", "+4%", "−2%", "+22%", "−6%", "+1%", "−31%"],
            "Quadrant": ["star", "star", "star", "keep", "review", "keep", "review"],
        })
        return {
            "state": "answer", "agent": "sales",
            "status": ["Computing KPIs for 2025 YTD…", "Rendering report…"],
            "text": "Cheesecake and Lemon Pie drive most of 2025's revenue. "
                    "Lemonade keeps falling (−31% like-for-like, rating 1.4) despite the 2024 price cut: "
                    "it's the one product to review. Period: 2025-01-01 → 2025-06-13 (partial year).",
            "artifact": {"type": "report", "kpis": kpis, "line": line, "quad": quad},
            "sources": [{"kind": "tool", "line": "bakery_sales_data.csv + bakery_reviews_data.csv · sales_report(period='ytd')"}],
        }
    if "by product" in q or "by month" in q or "sales" in q or "revenue" in q:
        bar = pd.DataFrame({"Revenue (€)": [4210, 3980, 2650, 2390, 1720, 910, 420]},
                           index=["Cheesecake", "Lemon Pie", "Brownie", "Ice Cream", "Hot Chocolate", "Croissant", "Lemonade"])
        return {
            "state": "answer", "agent": "sales",
            "status": ["Querying sales for 2024-Q3…"],
            "text": "In 2024-Q3 Cheesecake led revenue, just ahead of Lemon Pie. Lemonade was last.",
            "artifact": {"type": "bar", "data": bar},
            "sources": [{"kind": "tool", "line": "bakery_sales_data.csv · get_sales(period='2024-Q3', group_by='product')"}],
        }
    if "partial" in q:
        return {
            "state": "answer", "agent": "assistant", "partial": True,
            "status": ["Asking the sales agent…", "Asking the kitchen agent…"],
            "text": "Lemonade's rating fell from 2.9 to 1.4. I couldn't finish checking the recipe within the step limit.",
            "sources": [{"kind": "tool", "line": "bakery_reviews_data.csv · get_ratings(product='Lemonade')"}],
        }
    return {"state": "not_found", "status": ["Searching your documents…"]}


# ---------- rendering ----------

def render_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            if s["kind"] == "chunk":
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(f"**{s['title']}** · {s['section']}  \n<span class='mise-tag'>{s['doc']}</span>",
                                unsafe_allow_html=True)
                    with c2:
                        st.badge(s["collection"], color=COLLECTION_COLOR[s["collection"]])
                        st.caption(f"score {s['score']:.2f}")
                    st.markdown(f"<div class='mise-chunk'>{s['text']}</div>", unsafe_allow_html=True)
            elif s["kind"] == "restricted":
                st.badge("Restricted", icon=":material/lock:", color="red")
                st.markdown(f"**{s['title']}**  \n`{s['line']}`")
            else:
                st.markdown(f":material/table_chart: `{s['line']}`")


QUAD_COLOR = {"star": "#5E7A3A", "fix": "#C9822B", "keep": "#9C5A2B", "review": "#B33A2B"}


def quadrant_chart(df: pd.DataFrame) -> alt.LayerChart:
    """Rating × revenue with cut-off lines, corner names and a label on every dot."""
    x_cut, y_cut = df["Revenue (k€)"].median(), 4.0
    x_max = df["Revenue (k€)"].max() * 1.15
    x = alt.X("Revenue (k€):Q", scale=alt.Scale(domain=[0, x_max]), title="Revenue (k€) →")
    y = alt.Y("Avg rating:Q", scale=alt.Scale(domain=[0.4, 5.9]), title="Avg rating →", axis=alt.Axis(values=[1, 2, 3, 4, 5]))
    color = alt.Color("Quadrant:N", legend=None,
                      scale=alt.Scale(domain=list(QUAD_COLOR), range=list(QUAD_COLOR.values())))
    base = alt.Chart(df)
    dots = base.mark_circle(size=140, opacity=0.9).encode(x=x, y=y, color=color,
                                                          tooltip=["Product", "Revenue (k€)", "Avg rating", "Quadrant"])
    names = base.mark_text(align="left", dx=9, dy=-7, fontSize=12, color="#2E2219").encode(x=x, y=y, text="Product")
    rule_x = alt.Chart(pd.DataFrame({"v": [x_cut]})).mark_rule(strokeDash=[4, 4], color="#B8A48A").encode(x="v:Q")
    rule_y = alt.Chart(pd.DataFrame({"v": [y_cut]})).mark_rule(strokeDash=[4, 4], color="#B8A48A").encode(y="v:Q")
    corners = pd.DataFrame({
        "x": [x_max * 0.02, x_max * 0.98, x_max * 0.02, x_max * 0.98],
        "y": [5.7, 5.7, 0.6, 0.6],
        "label": ["KEEP · liked, sells little", "STAR · liked, sells a lot",
                  "REVIEW · disliked, sells little", "FIX · disliked, sells a lot"],
        "align": ["left", "right", "left", "right"],
        "Quadrant": ["keep", "star", "review", "fix"],
    })
    left, right = (
        alt.Chart(corners).transform_filter(alt.datum.align == side)
        .mark_text(fontSize=11, fontWeight="bold", opacity=0.75, align=side)
        .encode(x="x:Q", y="y:Q", text="label:N", color=color)
        for side in ("left", "right")
    )
    return (rule_x + rule_y + left + right + dots + names).properties(height=340)


def render_artifact(a: dict) -> None:
    if a["type"] == "table":
        st.dataframe(a["data"], hide_index=True, use_container_width=True)
    elif a["type"] == "bar":
        st.bar_chart(a["data"], height=260)
    elif a["type"] == "report":
        st.dataframe(a["kpis"], hide_index=True, use_container_width=True)
        t1, t2 = st.tabs(["Revenue by month", "Rating × revenue"])
        with t1:
            st.line_chart(a["line"], height=240)
        with t2:
            st.altair_chart(quadrant_chart(a["quad"]), use_container_width=True)
            st.caption("Each dot is a product. Right = sells more, up = customers like it more.")


def render_reply(r: dict, show_cached: bool) -> None:
    state = r["state"]
    if state == "not_found":
        with st.container(border=True):
            st.markdown(":material/search_off: I couldn't find that in your documents.")
        return
    if state == "refusal":
        st.warning("That's outside what I can help with in your role.", icon=":material/block:")
        return
    if state == "error":
        st.error("The kitchen's a bit busy: the model didn't answer in time.", icon=":material/error:")
        return
    st.markdown(r["text"], unsafe_allow_html=True)
    if "artifact" in r:
        render_artifact(r["artifact"])
    if r.get("partial"):
        st.caption(":material/hourglass_bottom: Partial answer: hit the step limit.")
    if r.get("sources"):
        render_sources(r["sources"])
    if show_cached and r.get("cached"):
        st.caption(":material/bolt: cached")


def stream_text(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.03)


# ---------- pages ----------

def login_page() -> None:
    st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)
    st.title("Mise")
    st.markdown("<span class='mise-tag'>everything in its place · your bakery's assistant</span>", unsafe_allow_html=True)
    with st.form("login"):
        user = st.text_input("Username")
        st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary", use_container_width=True):
            if user.lower() in USERS:
                st.session_state.user = user.lower()
                st.session_state.messages = []
                st.rerun()
            st.error("Unknown user.")
    with st.expander("Demo users"):
        st.table(pd.DataFrame(
            [{"User": u, "Password": f"{u}-demo", "Role": ROLE_LABEL[v[1]]} for u, v in USERS.items()]
        ).set_index("User"))


def chat_page() -> None:
    name, role, agents = USERS[st.session_state.user]
    with st.sidebar:
        st.title("Mise")
        st.markdown(f"**{name}**")
        st.badge(ROLE_LABEL[role], color=ROLE_COLOR[role])
        st.markdown("##### What I can help with")
        for a in agents:
            st.markdown(f"- {AGENT_BLURB[a]}")
        st.divider()
        show_cached = st.toggle("Prototype: show ⚡ cached tag", value=True)
        if st.button("Log out", icon=":material/logout:", use_container_width=True):
            st.session_state.clear()
            st.rerun()
        st.caption("Prototype triggers: allergens · 12 people · report · sales by product · secret · partial · error · anything else = not found")

    if not st.session_state.messages:
        st.markdown(f"### Good morning, {name}.")
        st.caption("Ask about what's in your documents. Answers show where they came from. "
                   "Each question is answered on its own.")

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑‍🍳" if m["role"] == "user" else "🥐"):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                render_reply(m["reply"], show_cached)

    question = st.chat_input("Ask Mise…")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🍳"):
        st.markdown(question)

    r = scenario(question, role)
    r["cached"] = any(m["role"] == "user" and m["content"].lower() == question.lower()
                      for m in st.session_state.messages[:-1])
    with st.chat_message("assistant", avatar="🥐"):
        slot = st.empty()
        with slot.status(r["status"][0], expanded=False) as status:
            for s in r["status"]:
                status.update(label=s)
                time.sleep(0 if r["cached"] else 0.8)
        slot.empty()  # status line disappears once the answer starts
        if r["state"] == "answer":
            st.write_stream(stream_text(r["text"].split(" <span")[0]))
            st.session_state.messages.append({"role": "assistant", "reply": r})
            st.rerun()  # re-render with citations, artifact and sources
        else:
            st.session_state.messages.append({"role": "assistant", "reply": r})
            render_reply(r, show_cached)
            if r["state"] == "error":
                st.button("Retry", icon=":material/refresh:")


if "user" not in st.session_state:
    login_page()
else:
    chat_page()
