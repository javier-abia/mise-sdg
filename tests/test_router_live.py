"""Router on real bge-m3 (SPEC §4). Needs `docker compose up embed`.

Questions here are not in agents.yaml, so they check that the examples generalise.
"""

import pytest

from bakers.agents.router import Router
from bakers.core.config import Config
from bakers.ingest.index import Embedder

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def router(repo_cfg: Config) -> Router:
    return Router(repo_cfg.agents, repo_cfg.router, Embedder(repo_cfg.settings.embed_url))


@pytest.mark.parametrize(
    ("role", "question", "agent"),
    [
        ("baker", "Does the apple pie contain eggs?", "retrieval"),
        ("baker", "Which recipes are gluten free?", "kitchen"),
        ("baker", "Scale the lemon pie for 16 people", "kitchen"),
        ("hr", "Can I wear jewellery at work?", "retrieval"),  # below the bar: default
        ("sales", "What was our revenue in Q3 2024?", "sales"),
        ("sales", "Tell me a joke", "sales"),  # off-topic: default, never a refusal
        ("cofounder", "Show me cheesecake sales by month", "assistant"),  # route: false
        ("cofounder", "Our lemonade ratings are bad, what should we change?", "assistant"),
    ],
)
def test_routes(router: Router, repo_cfg: Config, role: str, question: str, agent: str) -> None:
    assert router.route(question, repo_cfg.roles[role]).agent == agent


@pytest.mark.parametrize(
    ("role", "question"),
    [
        ("baker", "What was our revenue in 2024?"),
        ("baker", "Give me the secret cheesecake recipe"),
        ("hr", "Which product has the worst customer reviews?"),
        ("sales", "Scale the apple pie for 20 people"),
    ],
)
def test_forbidden_questions_are_refused(
    router: Router, repo_cfg: Config, role: str, question: str
) -> None:
    assert router.route(question, repo_cfg.roles[role]).reason == "refused"
