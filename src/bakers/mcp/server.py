"""The MCP server (SPEC §3): one HTTP app, one sub-server per agent, mounted by path.

Access is decided here, from the JWT in the `Authorization` header, never from the prompt:

- Identity: a token that isn't valid, unexpired and for a known role gets 401.
- Capability: each mount needs one capability (`MOUNTS`). A role without it gets 403.
- Data: `search_docs` searches only the role's collections. It takes no collection
  argument, and the schema rejects unknown arguments.

`/secret` re-checks the role inside the tool and writes one audit line, nothing else.
Every sub-server masks unexpected errors, so no exception text (paths, collection
names, recipe content) reaches the model; only deliberate `ToolError`s do.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken, TokenVerifier
from fastmcp.server.dependencies import get_access_token
from fastmcp.utilities.lifespan import combine_lifespans
from qdrant_client import QdrantClient
from starlette.applications import Starlette
from starlette.routing import Mount

from bakers.core.auth import Identity, verify_token
from bakers.core.config import Config, Role
from bakers.ingest.index import DENSE, DOMAINS, Embedder
from bakers.ingest.recipe import SECRET_FILES

# Mount path → the capability a role needs to reach it.
MOUNTS = {"docs": "retrieval", "sales": "sales", "kitchen": "kitchen", "secret": "secret"}
MCP_PATH = "/mcp"  # endpoint inside each mount: /docs/mcp, /secret/mcp, …
TOP_K = 3


def capabilities(role: Role) -> list[str]:
    caps = [a for a in role.agents if a in MOUNTS.values()]
    return [*caps, "secret"] if role.secret_access else caps


class RoleVerifier(TokenVerifier):
    """Bearer JWT → AccessToken whose scopes are the role's capabilities."""

    def __init__(self, secret: bytes, roles: dict[str, Role], capability: str) -> None:
        super().__init__(required_scopes=[capability])
        self._secret, self._roles = secret, roles

    async def verify_token(self, token: str) -> AccessToken | None:
        who = verify_token(self._secret, token, set(self._roles))
        if who is None:
            return None
        return AccessToken(
            token=token,
            client_id=who.user,
            subject=who.user,
            scopes=capabilities(self._roles[who.role]),
            claims={"sub": who.user, "role": who.role},
        )


def current_identity() -> Identity:
    """The caller, from the token the transport already verified."""
    token = get_access_token()
    if token is None:  # unreachable behind RoleVerifier; fail closed anyway
        raise ToolError("not authenticated")
    return Identity(user=token.claims["sub"], role=token.claims["role"])


Embed = Callable[[Sequence[str]], list[list[float]]]


@dataclass(frozen=True)
class Deps:
    qdrant: QdrantClient
    embed: Embed
    jwt_secret: bytes
    fernet: Fernet
    secret_dir: Path  # data/secret
    audit_log: Path  # logs/audit.log


def docs_server(roles: dict[str, Role], deps: Deps) -> FastMCP:
    mcp = FastMCP("docs", mask_error_details=True)

    @mcp.tool
    def search_docs(query: str) -> list[dict[str, Any]]:
        """Search the documents this user may read. Returns the top chunks with sources."""
        collections = [c for c in roles[current_identity().role].collections if c in DOMAINS]
        if not collections:
            return []
        vector = deps.embed([query])[0]
        hits = []
        for c in collections:
            points = deps.qdrant.query_points(c, query=vector, using=DENSE, limit=TOP_K).points
            hits += [(p.score, c, p.payload or {}) for p in points]
        hits.sort(key=lambda h: h[0], reverse=True)
        return [
            {
                "doc_id": p["doc_id"],
                "section": p.get("section"),
                "collection": c,
                "score": round(score, 4),
                "text": p["text"],
            }
            for score, c, p in hits[:TOP_K]
        ]

    return mcp


def secret_server(roles: dict[str, Role], deps: Deps) -> FastMCP:
    mcp = FastMCP("secret", mask_error_details=True)

    @mcp.tool
    def get_secret_recipe() -> dict[str, Any]:
        """The restricted recipe (co-founders only): recipe JSON and its full text."""
        who = current_identity()
        if not roles[who.role].secret_access:  # second check, after the mount's 403
            raise ToolError("not allowed")
        recipe_file, text_file = (deps.secret_dir / n for n in SECRET_FILES)
        recipe = json.loads(deps.fernet.decrypt(recipe_file.read_bytes()))
        text = deps.fernet.decrypt(text_file.read_bytes()).decode()
        deps.audit_log.parent.mkdir(parents=True, exist_ok=True)
        with deps.audit_log.open("a") as f:
            f.write(f"secret accessed by {who.user} at {datetime.now(UTC).isoformat()}\n")
        return {"recipe": recipe, "text": text}

    return mcp


def build_app(cfg: Config, deps: Deps) -> Starlette:
    servers = {
        "docs": docs_server(cfg.roles, deps),
        "sales": FastMCP("sales", mask_error_details=True),  # tools: #10
        "kitchen": FastMCP("kitchen", mask_error_details=True),  # tools: #11
        "secret": secret_server(cfg.roles, deps),
    }
    apps = {}
    for name, server in servers.items():
        server.auth = RoleVerifier(deps.jwt_secret, cfg.roles, MOUNTS[name])
        # Stateless + JSON: every request carries and is checked against its own token.
        apps[name] = server.http_app(path=MCP_PATH, stateless_http=True, json_response=True)
    return Starlette(
        routes=[Mount(f"/{name}", app=app) for name, app in apps.items()],
        lifespan=combine_lifespans(*(app.lifespan for app in apps.values())),
    )


def default_deps(cfg: Config) -> Deps:
    s = cfg.settings
    return Deps(
        qdrant=QdrantClient(url=s.qdrant_url),
        embed=Embedder(s.embed_url),
        jwt_secret=(s.secrets_dir / "jwt_secret").read_bytes(),
        fernet=Fernet((s.secrets_dir / "fernet_key").read_bytes()),
        secret_dir=s.data_dir / "secret",
        audit_log=s.logs_dir / "audit.log",
    )
