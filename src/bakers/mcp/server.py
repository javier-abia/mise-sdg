"""The MCP server (SPEC §3): one HTTP app, one sub-server per agent, mounted by path.

Access is decided here, from the JWT in the `Authorization` header, never from the prompt:

- Identity: a token that isn't valid, unexpired and for a known role gets 401.
- Capability: each mount needs one capability (`MOUNTS`). A role without it gets 403.
- Data: `search_docs` searches only the role's collections. It takes no collection
  argument, and the schema rejects unknown arguments. The pipeline is in `docs.py`.

`/secret` re-checks the role inside the tool and writes one audit line, nothing else.
Every sub-server masks unexpected errors, so no exception text (paths, collection
names, recipe content) reaches the model; only deliberate `ToolError`s do.
"""

import json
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
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from bakers.core.access import MOUNTS, capabilities
from bakers.core.auth import Identity, verify_token
from bakers.core.config import Config, DocType, Role
from bakers.ingest.index import DOMAINS, Embedder, Sparse, bm25
from bakers.ingest.recipe import SECRET_FILES
from bakers.kitchen.recipes import AllergenResult, Kitchen, Scaled, load_recipes
from bakers.kitchen.units import UNITS_FILE, Conversion, UnitTables, convert
from bakers.mcp.docs import Embed, Options, Rerank, Reranker, SearchResult, Section, search
from bakers.sales.db import RatingsGroup, SalesDB, SalesGroup
from bakers.sales.period import Compare

MCP_PATH = "/mcp"  # endpoint inside each mount: /docs/mcp, /secret/mcp, …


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


@dataclass(frozen=True)
class Deps:
    qdrant: QdrantClient
    embed: Embed
    rerank: Rerank
    jwt_secret: bytes
    fernet: Fernet
    secret_dir: Path  # data/secret
    audit_log: Path  # logs/audit.log
    sales: SalesDB
    kitchen: Kitchen
    units: UnitTables
    sparse: Sparse = bm25  # BM25 query vectors: Qdrant computes them, tests precompute


def docs_server(roles: dict[str, Role], deps: Deps, opts: Options) -> FastMCP:
    mcp = FastMCP("docs", mask_error_details=True)

    @mcp.tool
    def search_docs(
        query: str,
        product: str | None = None,
        section: Section | None = None,
        doc_type: DocType | None = None,
    ) -> SearchResult:
        """Search the documents this user may read. Returns up to 3 chunks with their
        sources (`doc_id`, `section`), or status `not_found` when nothing is relevant.
        `product` narrows to one recipe's product; an unknown one lists the valid names."""
        collections = [c for c in roles[current_identity().role].collections if c in DOMAINS]
        return search(
            deps.qdrant,
            deps.embed,
            deps.rerank,
            collections,
            query,
            product,
            section,
            doc_type,
            opts=opts,
            sparse=deps.sparse,
        )

    return mcp


def sales_server(db: SalesDB) -> FastMCP:
    """Every number comes from DuckDB; each result names the period it covers. `period` is
    one of 2024, 2024-Q3, 2024-05, last_month, ytd, all. "Now" is the last day of data."""
    mcp = FastMCP("sales", mask_error_details=True)

    @mcp.tool
    def get_sales(
        period: str,
        product: str | None = None,
        group_by: SalesGroup | None = None,
        compare: Compare | None = None,
    ) -> dict[str, Any]:
        """Revenue, units, orders and average order value for a period, optionally for one
        product, split by `group_by`, and compared like-for-like with the year before
        (`yoy`) or the period before (`previous`)."""
        return db.get_sales(period, product, group_by, compare)

    @mcp.tool
    def get_ratings(
        period: str, product: str | None = None, group_by: RatingsGroup | None = None
    ) -> dict[str, Any]:
        """Average star rating, review count, % positive (4-5) and % negative (1-2)."""
        return db.get_ratings(period, product, group_by)

    @mcp.tool
    def sales_report(period: str) -> dict[str, Any]:
        """Overview: KPIs per product, product mix, rating x revenue quadrant, what went up
        or down against the previous period, and price history."""
        return db.sales_report(period)

    return mcp


def kitchen_server(kitchen: Kitchen, units: UnitTables) -> FastMCP:
    """Public recipes only: the secret recipe is never in the kitchen's recipe files."""
    mcp = FastMCP("kitchen", mask_error_details=True)

    @mcp.tool
    def get_recipe(product: str) -> dict[str, Any]:
        """A recipe as JSON: ingredients, servings, times, utensils, steps, nutrition,
        allergens. `product` is a recipe title, a product the shop sells, or a doc_id.
        `time.total_min` is the whole time (active + inactive)."""
        return kitchen.recipe_json(product)

    @mcp.tool
    def scale_recipe(doc_id: str, servings: float) -> Scaled:
        """Every ingredient quantity scaled to `servings` (in the recipe's own serving unit).
        A recipe that gives a range of servings is scaled from the lower end; `note` says so."""
        return kitchen.scale_recipe(doc_id, servings)

    @mcp.tool
    def convert_units(
        qty: float, from_unit: str, to_unit: str, ingredient: str | None = None
    ) -> Conversion:
        """Convert a quantity: US volume (tsp, tbsp, fl oz, cup, pint, quart, gallon) and mL/L,
        oz/lb and g/kg. Volume <-> weight (cups to grams) needs `ingredient` and works only
        for the ingredients in the conversion table; any other is `refused`."""
        return convert(units, qty, from_unit, to_unit, ingredient)

    @mcp.tool
    def find_by_allergen(allergen: str, exclude: bool = True) -> AllergenResult:
        """Recipes without an allergen (`exclude=True`) or with it. A recipe is dropped if it
        lists the allergen as contains, may contain or conditional; `matches` says which."""
        return kitchen.find_by_allergen(allergen, exclude)

    return mcp


def secret_server(roles: dict[str, Role], deps: Deps) -> FastMCP:
    mcp = FastMCP("secret", mask_error_details=True)

    @mcp.tool
    def get_secret_recipe() -> dict[str, Any]:
        """The restricted recipe (co-founders only): its full text, with doc_id and product."""
        who = current_identity()
        if not roles[who.role].secret_access:  # second check, after the mount's 403
            raise ToolError("not allowed")
        recipe_file, text_file = (deps.secret_dir / n for n in SECRET_FILES)
        recipe = json.loads(deps.fernet.decrypt(recipe_file.read_bytes()))
        text = deps.fernet.decrypt(text_file.read_bytes()).decode()
        deps.audit_log.parent.mkdir(parents=True, exist_ok=True)
        with deps.audit_log.open("a") as f:
            f.write(f"secret accessed by {who.user} at {datetime.now(UTC).isoformat()}\n")
        # The text only: it holds everything the JSON does, in ~1k tokens instead of ~2.8k
        # for both, which overflowed the generator's 4096 context.
        return {"doc_id": recipe["doc_id"], "product": recipe["product"], "text": text}

    return mcp


def build_app(cfg: Config, deps: Deps) -> Starlette:
    servers = {
        "docs": docs_server(cfg.roles, deps, Options(hybrid=cfg.app.flags.hybrid)),
        "sales": sales_server(deps.sales),
        "kitchen": kitchen_server(deps.kitchen, deps.units),
        "secret": secret_server(cfg.roles, deps),
    }
    apps = {}
    for name, server in servers.items():
        server.auth = RoleVerifier(deps.jwt_secret, cfg.roles, MOUNTS[name])
        # Stateless + JSON: every request carries and is checked against its own token.
        apps[name] = server.http_app(path=MCP_PATH, stateless_http=True, json_response=True)

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return Starlette(
        routes=[
            Route("/health", health),  # no token: liveness for compose and the API's /ready
            *(Mount(f"/{name}", app=app) for name, app in apps.items()),
        ],
        lifespan=combine_lifespans(*(app.lifespan for app in apps.values())),
    )


def default_deps(cfg: Config) -> Deps:
    s = cfg.settings
    return Deps(
        qdrant=QdrantClient(url=s.qdrant_url),
        embed=Embedder(s.embed_url),
        rerank=Reranker(s.rerank_url),
        jwt_secret=(s.secrets_dir / "jwt_secret").read_bytes(),
        fernet=Fernet((s.secrets_dir / "fernet_key").read_bytes()),
        secret_dir=s.data_dir / "secret",
        audit_log=s.logs_dir / "audit.log",
        sales=SalesDB(s.dataset_dir / "Datasets", cfg.app.now),
        kitchen=Kitchen(load_recipes(s.data_dir / "recipes")),
        units=UnitTables.model_validate_json((s.data_dir / UNITS_FILE).read_text()),
    )
