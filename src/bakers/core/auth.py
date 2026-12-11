"""JWTs (SPEC §3): the role comes only from a token signed with `secrets/jwt_secret`.

The API issues tokens at login; the API and the MCP server both verify them here.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

ALGORITHM = "HS256"
TTL = timedelta(hours=8)


@dataclass(frozen=True)
class Identity:
    user: str
    role: str


def issue_token(secret: bytes, identity: Identity, *, ttl: timedelta = TTL) -> str:
    now = datetime.now(UTC)
    claims = {"sub": identity.user, "role": identity.role, "iat": now, "exp": now + ttl}
    return jwt.encode(claims, secret, algorithm=ALGORITHM)


def verify_token(secret: bytes, token: str, roles: set[str]) -> Identity | None:
    """The identity in a valid, unexpired token for a known role; None otherwise."""
    try:
        claims = jwt.decode(
            token, secret, algorithms=[ALGORITHM], options={"require": ["sub", "role", "exp"]}
        )
    except jwt.PyJWTError:
        return None
    user, role = claims["sub"], claims["role"]
    if not isinstance(role, str) or role not in roles:
        return None
    # `sub` lands in the audit log: one printable line, or the token is refused.
    if not isinstance(user, str) or not user.isprintable() or not user.strip():
        return None
    return Identity(user=user, role=role)
