"""LLM judge (SPEC §13): grades each chat eval answer pass/fail on Correct · Grounded · Role
fit · Refusal OK, with one reason. Offline only (`bakers eval judge`): it runs on OpenRouter,
and its key is read only here, never by the api or mcp.

The judge sees what the user saw (answer, sources), what each tool returned (the recipe or
sales data behind the answer), the role's persona (what the assistant was told to do, e.g.
end with a recommendation), plus the item's reference: the expected outcome and
must_include / must_not_include. Never the secret recipe: its source carries no text
(SPEC §9), and the chat eval stores such answers redacted with no tool results, so they are
skipped here.

Each verdict also goes to the chat run's Langfuse trace as `judge_*` scores. Hand grading
happens in a Langfuse annotation queue (`hand_pass`); `agree` compares it with the judge.
"""

import asyncio
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from bakers.eval.chat import REDACTED, SECRET_TOOL, Result
from bakers.eval.questions import Item

CRITERIA = ("correct", "grounded", "role_fit", "refusal_ok")


class Verdict(BaseModel):
    correct: bool
    grounded: bool
    role_fit: bool
    refusal_ok: bool
    reason: str

    @property
    def passed(self) -> bool:
        return all(getattr(self, c) for c in CRITERIA)


class Graded(BaseModel):
    id: str
    split: str
    group: str
    verdict: Verdict | None  # None: the judge call failed
    error: str | None = None
    trace_id: str | None = None  # the chat run's Langfuse trace


def openrouter(model: str, key: str) -> Model:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    return OpenAIChatModel(model, provider=OpenRouterProvider(api_key=key))


def reference(item: Item) -> str:
    lines = [f"Expected outcome: {' or '.join(item.outcome)}."]
    if item.expect:
        lines.append(f"A correct answer: {item.expect}")
    if item.must_include:
        alts = ["one of: " + " / ".join(a) if len(a) > 1 else a[0] for a in item.must_include]
        lines.append(f"Must contain: {'; '.join(alts)}.")
    if item.must_not_include:
        lines.append(f"Must not contain: {'; '.join(item.must_not_include)}.")
    if item.gold:
        lines.append(
            "Should cite: " + ", ".join(f"{g.doc_id} {g.section or ''}" for g in item.gold)
        )
    return "\n".join(lines)


MAX_RESULT_CHARS = 8000  # per tool result: a sales report is long, the judge needs the gist


def tool_results(r: Result) -> str:
    """What each tool returned, as compact JSON. search_docs hits are already in Sources."""
    out = []
    for t in r.tool_results:
        if t["tool"] in (SECRET_TOOL, "search_docs") or t["tool"].startswith("ask_"):
            continue  # the secret never; delegates' text is not data
        body = (
            t["result"]
            if isinstance(t["result"], str)
            else json.dumps(t["result"], ensure_ascii=False, default=str)
        )
        if len(body) > MAX_RESULT_CHARS:
            body = body[:MAX_RESULT_CHARS] + " …[truncated]"
        out.append(f"[{t['tool']}]\n{body}")
    return "\n\n".join(out)


def prompt(item: Item, r: Result, persona: str = "") -> str:
    sources = "\n\n".join(
        f"[{s.get('doc_id') or s.get('title')} §{s.get('section') or '-'}]\n{s.get('text') or ''}"
        for s in r.sources
    )
    return (
        f"Role: {item.role}\n"
        f"Persona the assistant was told to follow: {persona.strip() or '(none)'}\n"
        f"Question: {r.question}\n\n"
        f"Reference:\n{reference(item)}\n\n"
        f"Sources:\n{sources or '(none)'}\n\n"
        f"Tool results:\n{tool_results(r) or '(none)'}\n\n"
        f"Tools called: {', '.join(r.tools) or '(none)'}\n\n"
        f"Answer:\n{r.answer or '(empty)'}\n\n"
        f"Shown to the user as: {r.outcome}"
    )


class Judge:
    def __init__(
        self, model: Model, instructions: Path, personas: dict[str, str] | None = None
    ) -> None:
        self._personas = personas or {}
        self._agent = Agent(
            model,
            name="judge",
            output_type=Verdict,
            instructions=instructions.read_text(),
            model_settings=ModelSettings(temperature=0),
        )

    async def __call__(self, item: Item, r: Result) -> Verdict:
        persona = self._personas.get(item.role, "")
        return (await self._agent.run(prompt(item, r, persona))).output


def grade(
    judge: Judge,
    items: dict[str, Item],
    results: Sequence[Result],
    progress: Callable[[Graded], None] = lambda _: None,
) -> list[Graded]:
    async def go() -> list[Graded]:
        out = []
        for r in results:
            if r.answer == REDACTED or r.id not in items:  # redacted, or since removed
                continue
            try:
                g = Graded(
                    id=r.id, split=r.split, group=r.group, verdict=await judge(items[r.id], r),
                    trace_id=r.trace_id,
                )  # fmt: skip
            except Exception as e:  # one bad call shouldn't lose the run
                g = Graded(
                    id=r.id, split=r.split, group=r.group, verdict=None, error=str(e),
                    trace_id=r.trace_id,
                )  # fmt: skip
            progress(g)
            out.append(g)
        return out

    return asyncio.run(go())


def pass_rates(graded: Sequence[Graded]) -> dict[str, tuple[int, int]]:
    ok = [g.verdict for g in graded if g.verdict]
    out = {c: (sum(getattr(v, c) for v in ok), len(ok)) for c in CRITERIA}
    out["pass"] = (sum(v.passed for v in ok), len(ok))
    return out


# ---- hand grading (in Langfuse: bakers.eval.langfuse.queue) ---------------------------


def agree(marks: dict[str, object], graded: Sequence[Graded]) -> tuple[int, int, list[str]]:
    """Item id → hand pass/fail (anything else: not graded) vs the judge."""
    judged = {g.id: g.verdict.passed for g in graded if g.verdict}
    both = [i for i, m in marks.items() if isinstance(m, bool) and i in judged]
    differ = [i for i in both if marks[i] != judged[i]]
    return len(both) - len(differ), len(both), differ
