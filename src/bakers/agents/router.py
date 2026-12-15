"""Router (SPEC §4): question → one of the role's agents, or a fixed refusal. No LLM call.

0. Small talk ("hi", "thanks!", "what can you do?"), a whole message matching one of
   `router.smalltalk`, gets the role's fixed greeting: no agent, no LLM call. Below
   `min_similarity` it would reach the default agent, and a documents-only agent can only
   say "not found".
1. Keyword overrides ("for 12 people", "in grams" → kitchen), in agents.yaml order, for
   the role's own agents only. A keyword of an agent the role lacks proves nothing ("pay
   scale" is no recipe), so similarity decides those.
2. Otherwise bge-m3 cosine similarity to every agent's example questions; an agent scores
   its closest example.
3. The role's best agent answers if it clears `min_similarity`. If none does but an agent
   the role lacks does, the question is refused; if nothing clears it, the role's default
   agent answers. Examples of different agents overlap ("are the rolls rated well?" is
   near the kitchen's examples too), so a role is refused only when none of its own
   agents is a plausible fit, never because another agent fits a bit better.
4. A role with `route: false` keeps the refusal, but every question it may ask starts at
   its default agent, which reaches the others itself (the co-founder's assistant).
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from bakers.core.config import AgentSpec, Role, RouterSpec
from bakers.mcp.docs import Embed


@dataclass(frozen=True)
class Route:
    agent: str | None  # None: refused, or small talk
    reason: Literal["smalltalk", "keyword", "similarity", "default", "refused", "entry"]
    score: float | None = None  # best similarity, when computed


def _unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Router:
    def __init__(self, agents: Mapping[str, AgentSpec], spec: RouterSpec, embed: Embed) -> None:
        self._spec, self._embed = spec, embed
        self._smalltalk = [re.compile(p, re.IGNORECASE) for p in spec.smalltalk]
        self._keywords = [
            (name, re.compile(k, re.IGNORECASE)) for name, a in agents.items() for k in a.keywords
        ]
        owners = [name for name, a in agents.items() for _ in a.examples]
        vectors = embed([e for a in agents.values() for e in a.examples]) if owners else []
        self._examples = [(o, _unit(v)) for o, v in zip(owners, vectors, strict=True)]

    def scores(self, question: str) -> dict[str, float]:
        """Each agent's similarity: the cosine to its closest example."""
        q = _unit(self._embed([question])[0])
        out: dict[str, float] = {}
        for owner, v in self._examples:
            s = sum(a * b for a, b in zip(q, v, strict=True))
            out[owner] = max(out.get(owner, -1.0), s)
        return out

    def route(self, question: str, role: Role) -> Route:
        r = self._route(question, role)
        if r.agent is not None and not role.route:
            return Route(role.default, "entry", r.score)
        return r

    def smalltalk(self, question: str) -> bool:
        """A whole message of small talk ("hi", "thanks!"). Cheap: regexes only."""
        return any(p.search(question.strip()) for p in self._smalltalk)

    def _route(self, question: str, role: Role) -> Route:
        if self.smalltalk(question):
            return Route(None, "smalltalk")
        for name, pattern in self._keywords:
            if name in role.agents and pattern.search(question):
                return Route(name, "keyword")

        scores = self.scores(question)
        if not scores:
            return Route(role.default, "default")
        allowed = {a: s for a, s in scores.items() if a in role.agents}
        top = max(scores.values())
        if allowed:
            best = max(allowed, key=lambda a: allowed[a])
            if allowed[best] >= self._spec.min_similarity:
                return Route(best, "similarity", allowed[best])
        if top >= self._spec.min_similarity:
            return Route(None, "refused", top)
        return Route(role.default, "default", top)
