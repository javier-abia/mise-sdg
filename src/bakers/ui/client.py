"""The UI's side of the API (SPEC §9, §10): log in, who am I, and `/chat` as typed events.

No Streamlit here. The app streams `Event`s as they arrive, and folds them into a `Reply`
that it keeps for the history.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

# The API gives up on a question after ~60 s and says so; wait a little longer than that.
TIMEOUT = httpx.Timeout(10, read=90)
UNREACHABLE = "Mise can't reach its kitchen right now. Try again in a moment."


class Unauthorized(Exception):
    """Wrong credentials, or the token expired: log in again."""


@dataclass(frozen=True)
class Event:
    name: str
    data: Any


@dataclass(frozen=True)
class Me:
    user: str
    name: str
    role: str
    agents: list[str]


State = Literal["answer", "not_found", "refusal", "error"]


@dataclass
class Reply:
    """Everything one answer shows, folded from its events."""

    text: str = ""
    state: State = "answer"
    message: str = ""  # refusal or error text
    sources: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    agent: str | None = None
    partial: bool = False
    cached: bool = False
    seconds: float | None = None  # measured by the UI, from sending to `done`
    context: dict[str, Any] | None = None  # from `done`: send it with the next question

    def add(self, e: Event) -> None:
        match e.name:
            case "token":
                self.text += e.data
            case "sources":
                self.sources = e.data
            case "artifact":
                self.artifacts.append(e.data)
            case "not_found":
                self.state = "not_found"
            case "refusal":
                self.state, self.message = "refusal", e.data.get("message", "")
            case "error":
                self.state, self.message = "error", e.data.get("message", "")
            case "done":
                self.agent = e.data.get("agent")
                self.partial = bool(e.data.get("partial"))
                self.cached = bool(e.data.get("cached"))
                self.context = e.data.get("context")


class Api:
    def __init__(self, http: httpx.Client) -> None:
        self.http = http

    @classmethod
    def at(cls, base_url: str) -> "Api":
        return cls(httpx.Client(base_url=base_url, timeout=TIMEOUT))

    def login(self, username: str, password: str) -> str:
        r = self.http.post("/auth/login", json={"username": username, "password": password})
        if r.status_code in (401, 422):
            raise Unauthorized
        r.raise_for_status()
        return r.json()["access_token"]

    def me(self, token: str) -> Me:
        r = self.http.get("/me", headers=_auth(token))
        if r.status_code == 401:
            raise Unauthorized
        r.raise_for_status()
        return Me(**r.json())

    def chat(
        self, token: str, question: str, context: dict[str, Any] | None = None
    ) -> Iterator[Event]:
        """The answer's events as they arrive. `context` is the last `done`'s, for
        follow-ups. A dropped connection or a server failure ends the stream with an `error`
        event; an expired token raises `Unauthorized`."""
        body: dict[str, Any] = {"question": question}
        if context:
            body["context"] = context
        try:
            with self.http.stream("POST", "/chat", json=body, headers=_auth(token)) as r:
                if r.status_code == 401:
                    raise Unauthorized
                if r.status_code != 200:
                    yield Event("error", {"message": UNREACHABLE})
                    return
                yield from parse_sse(r.iter_lines())
        except httpx.HTTPError:
            yield Event("error", {"message": UNREACHABLE})


def parse_sse(lines: Iterator[str]) -> Iterator[Event]:
    """SSE lines → events. Each event is `event:` plus one or more `data:` lines (JSON)."""
    name, data = "message", []
    for line in lines:
        if not line:
            if data:
                yield Event(name, json.loads("\n".join(data)))
            name, data = "message", []
        elif line.startswith("event:"):
            name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data.append(line.removeprefix("data:").removeprefix(" "))
    if data:
        yield Event(name, json.loads("\n".join(data)))


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}
