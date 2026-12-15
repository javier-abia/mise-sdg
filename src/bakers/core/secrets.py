"""Local secrets in `secrets/` (git-ignored, mounted as compose `secrets:`)."""

import secrets
from pathlib import Path

from cryptography.fernet import Fernet

GENERATORS = {
    "jwt_secret": lambda: secrets.token_urlsafe(64).encode(),
    "fernet_key": Fernet.generate_key,
}


# Pasted by hand: created empty so compose can mount them; tracing stays off while empty.
EXTERNAL = ("langfuse_public_key", "langfuse_secret_key")


def init_secrets(secrets_dir: Path, *, force: bool = False) -> dict[str, bool]:
    """Create missing secret files and return {name: created}. `force` overwrites the
    generated ones; the external ones (pasted keys) are never overwritten."""
    secrets_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    created = {}
    for name in EXTERNAL:
        path = secrets_dir / name
        created[name] = not path.exists()
        if created[name]:
            path.touch(mode=0o600)
    for name, generate in GENERATORS.items():
        path = secrets_dir / name
        if path.exists() and not force:
            created[name] = False
            continue
        path.write_bytes(generate())
        path.chmod(0o600)
        created[name] = True
    return created
