"""Access control on the real MCP app (SPEC §3), with in-memory Qdrant and a fake embedder."""

from collections.abc import Iterator, Sequence
from dataclasses import replace

import httpx
import pytest
from conftest import call, serve, token, tools, word_sparse
from cryptography.fernet import Fernet
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError
from qdrant_client import QdrantClient
from test_kitchen import WORKBOOK
from test_sales import NOW, write_tiny

from bakers.core.config import Config
from bakers.ingest.chunk import Chunk
from bakers.ingest.index import DOMAINS, Embedder, sync
from bakers.ingest.recipe import Recipe, write_secret
from bakers.kitchen.recipes import Kitchen
from bakers.kitchen.units import read_units
from bakers.mcp import server
from bakers.mcp.server import Deps, build_app
from bakers.sales.db import SalesDB

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]
JWT = b"j" * 64
MARKER = "zz-secret-marker"


class FakeEmbedder(Embedder):
    """Every text gets the same vector, so every chunk scores the same."""

    def __init__(self) -> None:
        pass

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 1023 for _ in texts]


@pytest.fixture(scope="module")
def cfg(repo_cfg: Config) -> Config:
    return repo_cfg


@pytest.fixture(scope="module")
def deps(tmp_path_factory: pytest.TempPathFactory) -> Deps:
    tmp = tmp_path_factory.mktemp("mcp")
    qdrant = QdrantClient(":memory:")
    files = {
        f"{d}.md": (
            d,
            [
                Chunk(
                    doc_id=d,
                    source=f"{d}.md",
                    domain=d,
                    doc_type="policy",
                    chunk_index=0,
                    text=f"{d} text",
                )
            ],
        )
        for d in DOMAINS
    }
    sync(qdrant, FakeEmbedder(), files, "m", sparse=word_sparse)
    key = Fernet.generate_key()
    units = read_units("file_028", WORKBOOK)
    assert units is not None
    write_secret(tmp / "secret", key, Recipe(doc_id="s", product="Cheesecake"), MARKER)
    return Deps(
        qdrant,
        FakeEmbedder(),
        lambda _q, texts: [1.0] * len(texts),
        JWT,
        Fernet(key),
        tmp / "secret",
        tmp / "logs" / "audit.log",
        SalesDB(write_tiny(tmp / "ds"), NOW),
        Kitchen({"file_002": Recipe(doc_id="file_002", product="Lemon Pie")}),
        units,
        word_sparse,
    )


@pytest.fixture(scope="module")
def url(cfg: Config, deps: Deps) -> Iterator[str]:
    with serve(build_app(cfg, deps)) as u:
        yield u


def _post(url: str, mount: str, auth: str | None) -> int:
    headers = {"Accept": "application/json, text/event-stream"}
    if auth:
        headers["Authorization"] = f"Bearer {auth}"
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    return httpx.post(f"{url}/{mount}/mcp", json=body, headers=headers).status_code


@pytest.mark.parametrize("mount", ["docs", "sales", "kitchen", "secret"])
@pytest.mark.parametrize(
    "auth",
    [None, "not-a-jwt", token(b"x" * 64, "cofounder"), token(JWT, "admin")],
    ids=["missing", "garbage", "wrong-key", "unknown-role"],
)
def test_bad_token_is_401(url: str, mount: str, auth: str | None) -> None:
    assert _post(url, mount, auth) == 401


@pytest.mark.parametrize(
    ("role", "allowed"),
    [
        ("baker", {"docs", "kitchen"}),
        ("sales", {"sales"}),
        ("hr", {"docs"}),
        ("cofounder", {"docs", "sales", "kitchen", "secret"}),
    ],
)
def test_role_reaches_only_its_mounts(url: str, role: str, allowed: set[str]) -> None:
    status = {m: _post(url, m, token(JWT, role)) for m in ("docs", "sales", "kitchen", "secret")}
    assert {m for m, s in status.items() if s == 200} == allowed
    assert {s for m, s in status.items() if m not in allowed} <= {403}


@pytest.mark.parametrize(
    ("role", "allowed"),
    [("baker", {"bakery", "general"}), ("hr", {"hr", "general"}), ("cofounder", set(DOMAINS))],
)
def test_search_stays_in_role_collections(url: str, role: str, allowed: set[str]) -> None:
    hits = call(url, token(JWT, role), "docs", "search_docs", {"query": "anything"})["hits"]
    assert hits
    assert {h["collection"] for h in hits} <= allowed


def test_collection_argument_is_rejected(url: str) -> None:
    args = {"query": "plans", "collection": "strategy"}
    with pytest.raises(ToolError, match="collection"):
        call(url, token(JWT, "baker"), "docs", "search_docs", args)


def test_cofounder_reads_secret_and_is_audited(url: str, deps: Deps) -> None:
    out = call(url, token(JWT, "cofounder", user="carla"), "secret", "get_secret_recipe")
    assert out["text"] == MARKER
    assert (out["doc_id"], out["product"]) == ("s", "Cheesecake")
    line = deps.audit_log.read_text().splitlines()[-1]
    assert line.startswith("secret accessed by carla at ")
    assert MARKER not in deps.audit_log.read_text()


@pytest.mark.parametrize("role", ["baker", "sales", "hr"])
def test_secret_rejects_other_roles(url: str, deps: Deps, role: str) -> None:
    before = deps.audit_log.read_text() if deps.audit_log.exists() else ""
    with pytest.raises(MCPError) as e:
        call(url, token(JWT, role), "secret", "get_secret_recipe")
    assert MARKER not in str(e.value)
    assert (deps.audit_log.read_text() if deps.audit_log.exists() else "") == before


def test_secret_tool_rechecks_the_role(
    cfg: Config, deps: Deps, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even if a baker got past the mount (e.g. a config mistake), the tool refuses."""
    real = server.capabilities
    monkeypatch.setattr(server, "capabilities", lambda role: [*real(role), "secret"])
    with serve(build_app(cfg, deps)) as u, pytest.raises(ToolError, match="not allowed"):
        call(u, token(JWT, "baker"), "secret", "get_secret_recipe")


def test_mounts_expose_their_tools(url: str) -> None:
    cofounder = token(JWT, "cofounder")
    assert tools(url, cofounder, "docs") == ["search_docs"]
    assert tools(url, cofounder, "secret") == ["get_secret_recipe"]
    assert tools(url, cofounder, "sales") == ["get_sales", "get_ratings", "sales_report"]
    assert tools(url, cofounder, "kitchen") == [
        "get_recipe",
        "scale_recipe",
        "convert_units",
        "find_by_allergen",
    ]


def test_kitchen_cannot_read_the_secret_recipe(url: str) -> None:
    """The secret is only in /secret's ciphertext; the kitchen has public recipes only."""
    baker = token(JWT, "baker")
    assert (
        call(url, baker, "kitchen", "get_recipe", {"product": "lemon pie"})["doc_id"] == "file_002"
    )
    for name in ("Cheesecake", "s"):
        with pytest.raises(ToolError, match="no recipe"):
            call(url, baker, "kitchen", "get_recipe", {"product": name})


def test_kitchen_refuses_unknown_cup_weights(url: str) -> None:
    args = {"qty": 1, "from_unit": "cup", "to_unit": "g", "ingredient": "rice"}
    assert call(url, token(JWT, "baker"), "kitchen", "convert_units", args)["status"] == "refused"


def test_sales_tool_returns_json_and_retries_bad_args(url: str) -> None:
    out = call(url, token(JWT, "sales"), "sales", "get_sales", {"period": "all"})
    assert out["totals"]["orders"] == 4
    with pytest.raises(ToolError, match="Valid products"):
        call(url, token(JWT, "sales"), "sales", "get_ratings", {"period": "all", "product": "x"})


def test_unexpected_errors_are_masked(cfg: Config, deps: Deps) -> None:
    """A broken backend surfaces as a generic error, not its internals (collection names…)."""
    broken = replace(deps, qdrant=QdrantClient(":memory:"))  # no collections
    with serve(build_app(cfg, broken)) as u, pytest.raises(ToolError) as e:
        call(u, token(JWT, "baker"), "docs", "search_docs", {"query": "x"})
    assert str(e.value) == "Error calling tool 'search_docs'"
