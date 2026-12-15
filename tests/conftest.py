"""Shared fixtures; helpers to run the MCP app over HTTP and call it with a role token."""

import asyncio
import re
import socket
import threading
import time
import zlib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastmcp import Client
from qdrant_client import models
from starlette.applications import Starlette

from bakers.core.auth import Identity, issue_token
from bakers.core.config import Config, Settings, load_config

REPO = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def repo_cfg() -> Config:
    """The committed config, as loaded from the repo root (persona paths are relative)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(REPO)
        return load_config(Settings(_env_file=None))


@contextmanager
def serve(app: Starlette) -> Generator[str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join()


def token(secret: bytes, role: str, user: str = "test") -> str:
    return issue_token(secret, Identity(user, role))


def call(url: str, auth: str, mount: str, tool: str, args: dict[str, Any] | None = None) -> Any:
    async def go() -> Any:
        async with Client(f"{url}/{mount}/mcp", auth=auth) as c:
            return (await c.call_tool(tool, args or {})).structured_content

    return asyncio.run(go())


def tools(url: str, auth: str, mount: str) -> list[str]:
    async def go() -> list[str]:
        async with Client(f"{url}/{mount}/mcp", auth=auth) as c:
            return [t.name for t in await c.list_tools()]

    return asyncio.run(go())


def word_sparse(text: str) -> models.SparseVector:
    """A stand-in for Qdrant's BM25 in in-memory Qdrant (which can't run inference): one
    dimension per distinct lower-cased word, weight 1. Qdrant's IDF modifier still applies."""
    words = sorted({w for w in re.findall(r"\w+", text.lower())})
    return models.SparseVector(
        indices=[zlib.crc32(w.encode()) for w in words], values=[1.0] * len(words)
    )
