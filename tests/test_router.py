"""Router (SPEC §4): keyword overrides, similarity, default agent and the fixed refusal."""

from collections.abc import Sequence

import pytest

from bakers.agents.router import Route, Router
from bakers.core.config import AgentSpec, Config, RouterSpec

pytestmark = pytest.mark.unit

# Each word is one axis, weighted by how often it appears.
AXES = ["recipe", "revenue", "policy", "secret"]


def embed(texts: Sequence[str]) -> list[list[float]]:
    return [[float(t.lower().count(a)) for a in AXES] + [0.01] for t in texts]


def spec(examples: list[str], keywords: list[str] | None = None) -> AgentSpec:
    return AgentSpec(description="d", prompt="p.md", examples=examples, keywords=keywords or [])


AGENTS = {
    "retrieval": spec(["policy text"]),
    "sales": spec(["revenue figures"]),
    "kitchen": spec(["recipe card"], keywords=[r"\bfor \d+ people\b"]),
}
ROUTER = Router(AGENTS, RouterSpec(min_similarity=0.6, refusal="no"), embed)


@pytest.fixture(scope="module")
def chat_router(repo_cfg: Config) -> Router:
    """The committed small-talk patterns over the toy embedding."""
    return Router(AGENTS, repo_cfg.router, embed)


@pytest.fixture(scope="module")
def roles(repo_cfg: Config) -> Config:
    return repo_cfg


@pytest.mark.parametrize(
    ("role", "question", "route"),
    [
        ("baker", "the lemon pie recipe", Route("kitchen", "similarity")),
        ("baker", "scale it for 12 people", Route("kitchen", "keyword")),
        ("baker", "what is the policy", Route("retrieval", "similarity")),
        ("baker", "something unrelated", Route("retrieval", "default")),
        ("baker", "revenue last year", Route(None, "refused")),
        ("sales", "revenue last year", Route("sales", "similarity")),
        ("sales", "a recipe for 4 people", Route(None, "refused")),
        # kitchen's keyword, but sales lacks kitchen and nothing else fits: no refusal.
        ("sales", "rate it for 4 people", Route("sales", "default")),
        ("hr", "the policy for 4 people", Route("retrieval", "similarity")),
        ("sales", "something unrelated", Route("sales", "default")),
        ("hr", "the lemon pie recipe", Route(None, "refused")),
        # route: false, so the assistant takes every question, whatever fits best.
        ("cofounder", "revenue last year", Route("assistant", "entry")),
        ("cofounder", "something unrelated", Route("assistant", "entry")),
    ],
)
def test_route(roles: Config, role: str, question: str, route: Route) -> None:
    got = ROUTER.route(question, roles.roles[role])
    assert (got.agent, got.reason) == (route.agent, route.reason)


@pytest.mark.parametrize("role", ["baker", "hr", "sales", "cofounder"])
@pytest.mark.parametrize(
    "question",
    [
        "hi",
        "Hello!",
        "hello, good morning",
        "hey there",
        "thanks!",
        "Thank you so much.",
        "what can you do?",
        "Hi, what can you help me with?",
        "  how can you help?  ",
    ],
)
def test_smalltalk_gets_the_greeting(
    chat_router: Router, roles: Config, role: str, question: str
) -> None:
    got = chat_router.route(question, roles.roles[role])
    assert (got.agent, got.reason) == (None, "smalltalk")


@pytest.mark.parametrize(
    "question",
    [
        "hi, what is the recipe policy?",
        "thanks, now the recipe for 4 people",
        "what can you do with the leftover recipe?",
        "history of the recipe",  # starts with "hi"
        "Thanksgiving recipe",
    ],
)
def test_a_real_question_is_not_smalltalk(
    chat_router: Router, roles: Config, question: str
) -> None:
    assert chat_router.route(question, roles.roles["baker"]).reason != "smalltalk"


def test_an_allowed_fit_beats_a_better_forbidden_one(roles: Config) -> None:
    """Revenue fits sales best (0.78), but policy fits retrieval well enough (0.62)."""
    got = ROUTER.route("revenue " * 5 + "policy " * 4, roles.roles["hr"])
    assert (got.agent, got.reason) == ("retrieval", "similarity")
    assert ROUTER.scores("revenue " * 5 + "policy " * 4)["sales"] > 0.75


def test_unrouted_role_still_refuses(roles: Config) -> None:
    """`route: false` changes who answers, never whether a forbidden question is refused."""
    baker = roles.roles["baker"].model_copy(update={"route": False})
    got = ROUTER.route("the lemon pie recipe", baker)
    assert (got.agent, got.reason) == ("retrieval", "entry")
    assert ROUTER.route("revenue last year", baker).reason == "refused"
