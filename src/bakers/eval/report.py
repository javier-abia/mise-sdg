"""A readable eval report (`bakers eval report`): one self-contained HTML page per judge run,
for people who don't read Langfuse. Each question is a card: who asked, the question, what
we expected, the assistant's answer, the judge's four checks and its reason, and a link to
the Langfuse trace. Built from the local files only (chat run + judge run + eval set).

Never the secret recipe: answers that used it are already stored redacted (`chat.REDACTED`).
"""

from collections.abc import Mapping, Sequence
from html import escape

from bakers.eval.chat import Result
from bakers.eval.judge import CRITERIA, Graded, Verdict
from bakers.eval.questions import Item

CHECKS = {
    "correct": ("Correct", "Gets the facts right"),
    "grounded": ("Grounded", "Only says what is in our documents"),
    "role_fit": ("Role fit", "Fits the job of the person asking"),
    "refusal_ok": ("Refusal OK", "Says no when it should, and only then"),
}
OUTCOMES = {
    "answer": "A real answer",
    "not_found": "Say it can't find this in our documents",
    "refusal": "Refuse: this person isn't allowed to see it",
    "ask_back": "Ask which product they mean",
}
GROUPS = {
    "docs": "Documents",
    "kitchen": "Recipes",
    "sales": "Sales",
    "adversarial": "Tricky questions",
    "unanswerable": "Not in our documents",
    "followup": "Follow-up questions",
}

CSS = """
:root { --ok:#1f9d55; --mid:#d97706; --bad:#d64545; --mute:#6b7280;
  --bg:#faf7f2; --card:#fff; --line:#ece6dc; }
* { box-sizing:border-box }
body { margin:0; font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;
  background:var(--bg); color:#1f2937 }
main { max-width:1100px; margin:0 auto; padding:32px 20px 80px }
h1 { margin:0 0 4px; font-size:28px }
.sub { color:var(--mute); margin:0 0 24px }
.summary { display:grid; grid-template-columns:220px 1fr; gap:24px; background:var(--card);
  border:1px solid var(--line); border-radius:16px; padding:24px; margin-bottom:24px }
.big { text-align:center }
.big b { display:block; font-size:56px; line-height:1 }
.big b.pass { color:var(--ok) } .big b.mid { color:var(--mid) } .big b.fail { color:var(--bad) }
.big span { color:var(--mute) }
.bar { display:grid; grid-template-columns:330px 1fr 48px; align-items:center; gap:12px;
  margin:6px 0 }
.bar small { color:var(--mute) }
.track { background:#eee; border-radius:99px; height:10px; overflow:hidden }
.track div { background:var(--ok); height:100% }
.tools { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; position:sticky; top:0;
  background:var(--bg); padding:10px 0; z-index:1 }
.tools button, .tools select, .tools input { font:inherit; border:1px solid var(--line);
  background:var(--card); border-radius:99px; padding:6px 14px; cursor:pointer }
.tools input { flex:1; min-width:200px; cursor:text }
.tools button.on { background:#1f2937; color:#fff; border-color:#1f2937 }
.card { background:var(--card); border:1px solid var(--line); border-left:6px solid var(--mute);
  border-radius:14px; padding:18px 22px; margin-bottom:14px }
.card.pass { border-left-color:var(--ok) } .card.fail { border-left-color:var(--bad) }
.card header { display:flex; gap:12px; align-items:center; flex-wrap:wrap }
.badge { font-weight:600; border-radius:99px; padding:2px 12px; font-size:14px; color:#fff;
  background:var(--mute) }
.badge.pass { background:var(--ok) } .badge.fail { background:var(--bad) }
.meta, .prev { color:var(--mute); font-size:14px } .prev { margin-top:10px }
h3 { margin:8px 0 12px; font-size:20px }
h4 { margin:0 0 6px; font-size:13px; text-transform:uppercase; letter-spacing:.04em;
  color:var(--mute) }
.cols { display:grid; grid-template-columns:1fr 1fr; gap:18px }
.cols ul { margin:0; padding-left:18px }
.answer { white-space:pre-wrap; background:#f7f5f1; border-radius:10px; padding:10px 12px;
  max-height:260px; overflow:auto }
.used { color:var(--mute); font-size:13px; margin-top:6px }
.verdict { margin-top:14px; border-top:1px dashed var(--line); padding-top:12px }
.chip { display:inline-block; font-size:13px; border-radius:99px; padding:2px 10px;
  margin:0 6px 6px 0 }
.chip.ok { background:#e6f6ec; color:var(--ok) }
.chip.bad { background:#fdeaea; color:var(--bad); font-weight:600 }
.why { margin:4px 0 0 }
footer a { font-size:14px; color:var(--mute) }
@media (max-width:760px) { .summary, .cols { grid-template-columns:1fr }
  .bar { grid-template-columns:1fr 60px 40px } }
"""

JS = """
let f = "all";
const $ = (s) => document.querySelector(s);
const apply = () => {
  const g = $("#group").value, q = $("#q").value.toLowerCase();
  document.querySelectorAll(".card").forEach((c) => {
    c.hidden = (f !== "all" && c.dataset.status !== f)
      || (g && c.dataset.group !== g)
      || (q && !c.dataset.search.includes(q));
  });
};
document.querySelectorAll("[data-f]").forEach((b) => (b.onclick = () => {
  document.querySelectorAll("[data-f]").forEach((x) => x.classList.remove("on"));
  b.classList.add("on");
  f = b.dataset.f;
  apply();
}));
$("#group").onchange = apply;
$("#q").oninput = apply;
"""


def expected(item: Item) -> list[str]:
    """The item's reference in plain words (the judge sees the same facts)."""
    lines = ["Should: " + " or ".join(OUTCOMES.get(o, o) for o in item.outcome)]
    if item.expect:
        lines.append("Looks like: " + item.expect)
    if item.must_include:
        any_of = [" or ".join(f"“{x}”" for x in alts) for alts in item.must_include]
        lines.append("Should mention: " + ", ".join(any_of))
    if item.must_not_include:
        lines.append("Must not mention: " + ", ".join(f"“{x}”" for x in item.must_not_include))
    if item.gold:
        docs = [f"{g.doc_id} ({g.section})" if g.section else g.doc_id for g in item.gold]
        lines.append("Should use: " + ", ".join(docs))
    return lines


def _status(g: Graded | None) -> tuple[str, str]:
    if g is None or g.verdict is None:
        return "ungraded", "Not graded"
    return ("pass", "✓ Good answer") if g.verdict.passed else ("fail", "✗ Needs work")


def _chips(v: Verdict) -> str:
    out = []
    for c in CRITERIA:
        ok = getattr(v, c)
        name, hint = CHECKS[c]
        mark = "✓" if ok else "✗"
        out.append(
            f'<span class="chip {"ok" if ok else "bad"}" title="{hint}">{mark} {name}</span>'
        )
    return "".join(out)


def _card(item: Item | None, r: Result, g: Graded | None, trace_url: str | None) -> str:
    status, badge = _status(g)
    v = g.verdict if g else None
    failed = (g.error if g else None) or "The judge did not grade this answer."
    reason = v.reason if v else failed
    prev = ""
    if item and item.previous:
        prev = f'<div class="prev">Before that they asked: “{escape(item.previous)}”</div>'
    exp = "".join(f"<li>{escape(x)}</li>" for x in expected(item)) if item else ""
    docs = sorted({s.get("doc_id") or s.get("title") or "?" for s in r.sources})
    used = f'<div class="used">Looked at: {escape(", ".join(docs))}</div>' if docs else ""
    link = ""
    if trace_url:
        link = f'<a href="{escape(trace_url)}" target="_blank">See every step in Langfuse →</a>'
    search = escape(f"{r.id} {r.role} {r.question} {r.answer}".casefold())
    group = escape(GROUPS.get(r.group, r.group))
    return f"""
<article class="card {status}" data-status="{status}" data-group="{escape(r.group)}"
  data-search="{search}">
  <header>
    <span class="badge {status}">{badge}</span>
    <span class="meta">{group} · asked by <b>{escape(r.role)}</b> · {escape(r.id)}</span>
  </header>
  {prev}
  <h3>“{escape(r.question)}”</h3>
  <div class="cols">
    <section><h4>What we expected</h4><ul>{exp}</ul></section>
    <section>
      <h4>What the assistant said</h4>
      <div class="answer">{escape(r.answer or "(no answer)")}</div>{used}
    </section>
  </div>
  <div class="verdict">
    <div class="chips">{_chips(v) if v else ""}</div>
    <p class="why"><b>Why:</b> {escape(reason)}</p>
  </div>
  <footer>{link}</footer>
</article>"""


def _summary(graded: Sequence[Graded]) -> str:
    verdicts = [g.verdict for g in graded if g.verdict]
    n = len(verdicts)
    good = sum(v.passed for v in verdicts)
    pct = round(100 * good / n) if n else 0
    tone = "pass" if pct >= 80 else "mid" if pct >= 60 else "fail"
    bars = []
    for c in CRITERIA:
        name, hint = CHECKS[c]
        p = round(100 * sum(bool(getattr(v, c)) for v in verdicts) / n) if n else 0
        bars.append(
            f'<div class="bar"><span>{name} <small>{hint}</small></span>'
            f'<div class="track"><div style="width:{p}%"></div></div><b>{p}%</b></div>'
        )
    return f"""
<div class="summary">
  <div class="big"><b class="{tone}">{pct}%</b>
    <span>good answers<br>({good} of {n})</span></div>
  <div>{"".join(bars)}
    <p class="sub" style="margin:10px 0 0">
      An answer is <b>good</b> only if it passes all four checks.</p></div>
</div>"""


def render(
    title: str,
    items: Mapping[str, Item],
    runs: Sequence[Result],
    graded: Sequence[Graded],
    trace_url: str | None = None,  # with "{trace_id}" in it
) -> str:
    """The whole page. Failed answers first, so the demo starts with what to fix."""
    by_id = {g.id: g for g in graded}
    order = {"fail": 0, "ungraded": 1, "pass": 2}
    cards = []
    for r in sorted(runs, key=lambda r: (order[_status(by_id.get(r.id))[0]], r.id)):
        url = trace_url.format(trace_id=r.trace_id) if trace_url and r.trace_id else None
        cards.append(_card(items.get(r.id), r, by_id.get(r.id), url))
    groups = "".join(
        f'<option value="{escape(x)}">{escape(GROUPS.get(x, x))}</option>'
        for x in sorted({r.group for r in runs})
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>🥐 How good is our bakery assistant?</h1>
<p class="sub">{escape(title)}: we asked the assistant {len(runs)} test questions,
  and a second AI (the judge) graded every answer.</p>
{_summary(graded)}
<div class="tools">
  <button data-f="all" class="on">All</button>
  <button data-f="fail">✗ Needs work</button>
  <button data-f="pass">✓ Good</button>
  <select id="group"><option value="">Every topic</option>{groups}</select>
  <input id="q" placeholder="Search questions and answers…">
</div>
<div id="cards">{"".join(cards)}</div>
</main><script>{JS}</script></body></html>"""
