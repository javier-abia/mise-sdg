from datetime import timedelta

import jwt
import pytest

from bakers.core.auth import ALGORITHM, Identity, issue_token, verify_token

pytestmark = pytest.mark.unit
SECRET = b"s" * 64
ROLES = {"baker", "cofounder"}


def test_round_trip() -> None:
    token = issue_token(SECRET, Identity("ana", "baker"))
    assert verify_token(SECRET, token, ROLES) == Identity("ana", "baker")


@pytest.mark.parametrize(
    "token",
    [
        issue_token(b"x" * 64, Identity("ana", "cofounder")),  # wrong key
        issue_token(SECRET, Identity("ana", "baker"), ttl=timedelta(seconds=-1)),  # expired
        issue_token(SECRET, Identity("ana", "admin")),  # unknown role
        jwt.encode({"sub": "ana", "role": "cofounder"}, SECRET, ALGORITHM),  # no exp
        jwt.encode({"sub": "ana", "role": "cofounder", "exp": 9999999999}, "", "none"),
        issue_token(SECRET, Identity("", "baker")),  # empty user
        issue_token(SECRET, Identity("ana\nsecret accessed by carla", "baker")),  # forged audit
        "not-a-jwt",
    ],
    ids=[
        "wrong-key",
        "expired",
        "unknown-role",
        "no-exp",
        "alg-none",
        "empty-sub",
        "newline-sub",
        "garbage",
    ],
)
def test_rejected(token: str) -> None:
    assert verify_token(SECRET, token, ROLES) is None


def test_edited_role_is_rejected() -> None:
    """A baker's signature on a co-founder payload."""
    header, _, sig = issue_token(SECRET, Identity("ana", "baker")).split(".")
    claims = {"sub": "ana", "role": "cofounder", "exp": 9999999999}
    payload = jwt.encode(claims, b"?" * 64, ALGORITHM).split(".")[1]
    assert verify_token(SECRET, f"{header}.{payload}.{sig}", ROLES) is None
