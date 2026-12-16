"""The HTTP API (SPEC §9): login, who am I, `/chat` as SSE, health and readiness.

The role comes only from the JWT, verified on every request (SPEC §3): no request body has
a role field. The same token goes on to the MCP server, which checks it again.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

import bcrypt
import httpx
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from bakers.api.chat import Chat, ChatRequest
from bakers.core.auth import Identity, issue_token, verify_token
from bakers.core.config import Config

# Compared against when the user is unknown, so a wrong name takes as long as a wrong password.
_DUMMY_HASH = bcrypt.hashpw(b"not-a-user", bcrypt.gensalt())


class LoginRequest(BaseModel):
    username: str = Field(max_length=64)
    password: str  # no length limit here: a 422 would echo it back. Checked in login.


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class Me(BaseModel):
    user: str
    name: str
    role: str
    agents: list[str]


@dataclass(frozen=True)
class Probe:
    """One dependency `/ready` checks: GET `url` must answer 200."""

    name: str
    url: str


def probes(cfg: Config) -> list[Probe]:
    s = cfg.settings
    return [
        Probe("llm", f"{s.llm_url}/health"),
        Probe("embed", f"{s.embed_url}/health"),
        Probe("rerank", f"{s.rerank_url}/health"),
        Probe("mcp", f"{s.mcp_url}/health"),
        Probe("qdrant", f"{s.qdrant_url}/readyz"),
    ]


def build_app(cfg: Config, chat: Chat, jwt_secret: bytes, checks: list[Probe]) -> FastAPI:
    app = FastAPI(title="Mise API", docs_url=None, redoc_url=None)
    bearer = HTTPBearer(auto_error=False)

    def identity(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> tuple[Identity, str]:
        who = verify_token(jwt_secret, creds.credentials, set(cfg.roles)) if creds else None
        if creds is None or who is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "invalid or expired token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return who, creds.credentials

    Auth = Annotated[tuple[Identity, str], Depends(identity)]

    @app.post("/auth/login")
    async def login(body: LoginRequest) -> LoginResponse:
        user = cfg.users.get(body.username)
        hashed = user.password.encode() if user else _DUMMY_HASH
        password = body.password.encode()
        # bcrypt refuses over 72 bytes (multi-byte characters): a wrong password either way.
        ok = len(password) <= 72 and await asyncio.to_thread(bcrypt.checkpw, password, hashed)
        if not user or not ok:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong username or password")
        return LoginResponse(
            access_token=issue_token(jwt_secret, Identity(body.username, user.role))
        )

    @app.get("/me")
    def me(auth: Auth) -> Me:
        who, _ = auth
        user = cfg.users.get(who.user)
        name = user.name if user else who.user
        return Me(user=who.user, name=name, role=who.role, agents=cfg.roles[who.role].agents)

    @app.post("/chat", response_class=EventSourceResponse)
    async def chat_(body: ChatRequest, auth: Auth) -> AsyncIterator[ServerSentEvent]:
        # A client that leaves cancels this generator, and with it the agent run.
        who, token = auth
        async for e in chat.stream(body.question, who, token, body.context):
            yield ServerSentEvent(event=e.name, data=e.data)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> dict[str, object]:
        async with httpx.AsyncClient(timeout=3) as http:
            results = await asyncio.gather(*(_up(http, p.url) for p in checks))
        services = {p.name: ok for p, ok in zip(checks, results, strict=True)}
        body = {"ready": all(results), "services": services}
        if not all(results):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, body)
        return body

    return app


async def _up(http: httpx.AsyncClient, url: str) -> bool:
    try:
        return (await http.get(url)).status_code == 200
    except httpx.HTTPError:
        return False


def default_app(cfg: Config) -> FastAPI:
    from bakers.agents.build import llm
    from bakers.agents.router import Router
    from bakers.api.chat import JsonLines
    from bakers.core import tracing
    from bakers.ingest.index import Embedder

    s = cfg.settings
    tracing.setup(s, environment="production", required=False)  # only with its keys
    chat = Chat(
        cfg,
        llm(s.llm_url, cfg.app.max_tokens, cfg.models["llm"].one_system_message),
        lambda: Router(cfg.agents, cfg.router, Embedder(s.embed_url)),
        JsonLines(s.logs_dir / "api.jsonl"),
    )
    return build_app(cfg, chat, (s.secrets_dir / "jwt_secret").read_bytes(), probes(cfg))
