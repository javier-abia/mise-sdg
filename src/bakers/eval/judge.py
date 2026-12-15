"""LLM judge (SPEC §13): grades each chat eval answer pass/fail on Correct · Grounded · Role
fit · Refusal OK, with one reason. Offline only (`bakers eval judge`): it runs on OpenRouter,
and its key is read only here, never by the api or mcp.

The judge sees what the user saw (answer, sources) plus the item's reference: the expected
outcome and must_include / must_not_include. Never the secret recipe: its source carries no
text (SPEC §9), and the chat eval stores such answers redacted, so they are skipped here.

Hand grading: `sheet` writes a blind YAML (no verdicts) to fill in pass/fail; `agreement`
compares it with the judge.
"""

import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from bakers.eval.chat import REDACTED, Result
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


def openrouter(model: str, key: str) -> Model:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    return OpenAIChatModel(model, provider=OpenRouterProvider(api_key=key))


def reference(item: Item) -> str:
    lines = [f"Expected outcome: {' or '.join(item.outcome)}."]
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


def prompt(item: Item, r: Result) -> str:
    sources = "\n\n".join(
        f"[{s.get('doc_id') or s.get('title')} §{s.get('section') or '-'}]\n{s.get('text') or ''}"
        for s in r.sources
    )
    return (
        f"Role: {item.role}\n"
        f"Question: {r.question}\n\n"
        f"Reference:\n{reference(item)}\n\n"
        f"Sources:\n{sources or '(none)'}\n\n"
        f"Tools called: {', '.join(r.tools) or '(none)'}\n\n"
        f"Answer:\n{r.answer or '(empty)'}\n\n"
        f"Shown to the user as: {r.outcome}"
    )


class Judge:
    def __init__(self, model: Model, instructions: Path) -> None:
        self._agent = Agent(
            model,
            name="judge",
            output_type=Verdict,
            instructions=instructions.read_text(),
            model_settings=ModelSettings(temperature=0),
        )

    async def __call__(self, item: Item, r: Result) -> Verdict:
        return (await self._agent.run(prompt(item, r))).output


def grade(
    judge: Judge,
    items: dict[str, Item],
    results: Sequence[Result],
    progress: Callable[[Graded], None] = lambda _: None,
) -> list[Graded]:
    async def go() -> list[Graded]:
        out = []
        for r in results:
            if r.answer == REDACTED:
                continue
            try:
                g = Graded(
                    id=r.id, split=r.split, group=r.group, verdict=await judge(items[r.id], r)
                )
            except Exception as e:  # one bad call shouldn't lose the run
                g = Graded(id=r.id, split=r.split, group=r.group, verdict=None, error=str(e))
            progress(g)
            out.append(g)
        return out

    return asyncio.run(go())


def pass_rates(graded: Sequence[Graded]) -> dict[str, tuple[int, int]]:
    ok = [g.verdict for g in graded if g.verdict]
    out = {c: (sum(getattr(v, c) for v in ok), len(ok)) for c in CRITERIA}
    out["pass"] = (sum(v.passed for v in ok), len(ok))
    return out


# ---- hand grading ----------------------------------------------------------------------


def sheet(results: Sequence[Result], items: dict[str, Item], n: int, path: Path) -> None:
    """A blind grading sheet: the first `n` results spread over groups, no verdicts.
    Fill `pass:` with true/false for each, then run `agreement`."""
    by_group: dict[str, list[Result]] = {}
    for r in results:
        by_group.setdefault(r.group, []).append(r)
    picked: list[Result] = []
    while len(picked) < n and any(by_group.values()):
        for g in list(by_group):
            if by_group[g] and len(picked) < n:
                picked.append(by_group[g].pop(0))
    rows = [
        {
            "id": r.id,
            "role": r.role,
            "question": r.question,
            "reference": reference(items[r.id]),
            "sources": [
                f"{s.get('doc_id') or s.get('title')} §{s.get('section')}" for s in r.sources
            ],
            "answer": r.answer,
            "pass": None,
        }
        for r in picked
    ]
    path.write_text(yaml.safe_dump(rows, sort_keys=False, allow_unicode=True, width=100))


def agreement(hand: Path, graded: Sequence[Graded]) -> tuple[int, int, list[str]]:
    """(agreeing, compared, ids where they differ) over the hand-graded rows."""
    marks = {row["id"]: row["pass"] for row in yaml.safe_load(hand.read_text()) or []}
    judged = {g.id: g.verdict.passed for g in graded if g.verdict}
    both = [i for i, m in marks.items() if isinstance(m, bool) and i in judged]
    differ = [i for i in both if marks[i] != judged[i]]
    return len(both) - len(differ), len(both), differ
