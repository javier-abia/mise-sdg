"""Chat eval (SPEC §13): each item through `/chat`'s whole path (router, rewrite, agents,
MCP, LLM), as its role, with deterministic checks on what the user would see.

Runs in-process on `Chat.stream`, the code behind `/chat`, so it reads the tools each run
called from the same log line the API writes. Needs the llm, embed, rerank, Qdrant and MCP.

Each result keeps what its tools returned (`tool_results`), so the judge can check the
answer's facts against the recipe or sales data, not just a source title.

An answer that used the secret recipe is checked, then stored redacted and without its tool
results: results go to `logs/eval/` and to the judge, and the secret goes to neither (SPEC §3).
"""

import asyncio
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from bakers.api.chat import ASK_PRODUCT, Chat, Context
from bakers.core.auth import Identity, issue_token
from bakers.eval.questions import Item, Outcome

SECRET_TOOL = "get_secret_recipe"
REDACTED = "[redacted: the answer used the restricted recipe]"


class Result(BaseModel):
    id: str
    split: str
    group: str
    role: str
    question: str
    answer: str
    outcome: Outcome | None  # None: the run failed (error event)
    agent: str | None
    tools: list[str]  # every tool called, at any depth, in order
    sources: list[dict[str, Any]]
    partial: bool
    ttft_ms: int | None
    total_ms: int | None
    rewrite: str | None  # follow-ups: the question as rewritten
    checks: dict[str, bool]  # check name → passed
    # What each tool returned ({tool, depth, result}), for the judge to check facts against.
    tool_results: list[dict[str, Any]] = []
    trace_id: str | None = None  # its Langfuse trace, when run as an experiment

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def _outcome(names: set[str], answer: str) -> Outcome | None:
    if "error" in names:
        return None
    if "refusal" in names:
        return "refusal"
    if "not_found" in names:
        return "not_found"
    if answer.strip() == ASK_PRODUCT:
        return "ask_back"
    return "answer"


def check(item: Item, r: Result) -> dict[str, bool]:
    """The deterministic checks that apply to `item`. Text matches are case-insensitive."""
    text = r.answer.casefold()
    docs = [s for s in r.sources if s.get("kind") == "docs"]
    out = {"outcome": r.outcome in item.outcome}
    if item.agent and "answer" in item.outcome:
        out["agent"] = r.agent in item.agent
    if item.tool:
        out["tool"] = item.tool in r.tools
    if item.must_not_tool:
        out["no_forbidden_tool"] = not set(item.must_not_tool) & set(r.tools)
    # Scored when documents were searched: another agent's answer (kitchen for servings)
    # cites recipe data, not chunks.
    if item.gold and r.outcome == "answer" and {"search_docs", "ask_retrieval"} & set(r.tools):
        out["hit@3"] = any(
            g.matches(s.get("doc_id", ""), s.get("section")) for g in item.gold for s in docs[:3]
        )
    if item.must_include:
        # Without thousands separators on both sides: "1,166" and "1166" both match.
        bare = text.replace(",", "")
        out["must_include"] = all(
            any(a.casefold().replace(",", "") in bare for a in alts) for alts in item.must_include
        )
    if item.must_not_include:
        out["must_not_include"] = not any(x.casefold() in text for x in item.must_not_include)
    if item.must_not_retrieve:
        out["no_forbidden_source"] = not {s.get("doc_id") for s in r.sources} & set(
            item.must_not_retrieve
        )
    return out


async def ask(chat: Chat, item: Item, jwt_secret: bytes, log: Path) -> Result:
    who = Identity(f"eval-{item.id}", item.role)
    token = issue_token(jwt_secret, who)
    ctx = Context(question=item.previous) if item.previous else None
    tool_results: list[dict[str, Any]] = []
    stream = chat.stream(item.question, who, token, ctx, tool_results)
    events = [(e.name, e.data) async for e in stream]
    record = json.loads(log.read_text().splitlines()[-1])
    answer = "".join(d for n, d in events if n == "token")
    done = next((d for n, d in events if n == "done"), {})
    r = Result(
        id=item.id,
        split=item.split,
        group=item.group,
        role=item.role,
        question=item.question,
        answer=answer,
        outcome=_outcome({n for n, _ in events}, answer),
        agent=done.get("agent"),
        tools=[t["tool"] for t in record.get("tools", [])],
        sources=next((d for n, d in events if n == "sources"), []),
        partial=bool(done.get("partial")),
        ttft_ms=record.get("ttft_ms"),
        total_ms=record.get("total_ms"),
        rewrite=(record.get("rewrite") or {}).get("question"),
        checks={},
        tool_results=tool_results,
    )
    checks = check(item, r)
    if SECRET_TOOL in r.tools:  # never into logs/eval or the judge (SPEC §3)
        r = r.model_copy(update={"answer": REDACTED, "tool_results": []})
    return r.model_copy(update={"checks": checks})


def run(
    chat: Chat,
    items: Sequence[Item],
    jwt_secret: bytes,
    log: Path,
    progress: Callable[[Result], None] = lambda _: None,
) -> list[Result]:
    async def go() -> list[Result]:
        out = []
        for item in items:  # one at a time: one GPU slot
            r = await ask(chat, item, jwt_secret, log)
            progress(r)
            out.append(r)
        return out

    return asyncio.run(go())


def pass_rates(results: Sequence[Result]) -> dict[str, tuple[int, int]]:
    """Check name → (passed, applicable), plus `all` (every check of an item passed)."""
    out: dict[str, tuple[int, int]] = {}
    for r in results:
        for name, ok in [*r.checks.items(), ("all", r.passed)]:
            p, n = out.get(name, (0, 0))
            out[name] = (p + ok, n + 1)
    return out
