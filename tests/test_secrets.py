from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from typer.testing import CliRunner

from bakers.cli import app

pytestmark = pytest.mark.unit
REPO = Path(__file__).parent.parent
runner = CliRunner()


def test_secrets_init_creates_then_keeps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    secrets = tmp_path / "secrets"
    monkeypatch.setenv("BAKERS_SECRETS_DIR", str(secrets))

    first = runner.invoke(app, ["secrets", "init"])
    assert first.exit_code == 0, first.output
    assert first.output.count("created") == 4
    assert (secrets / "langfuse_public_key").read_text() == ""  # pasted by hand later
    key = (secrets / "fernet_key").read_bytes()
    Fernet(key)  # a valid key
    assert len((secrets / "jwt_secret").read_bytes()) >= 64
    assert (secrets / "jwt_secret").stat().st_mode & 0o777 == 0o600

    second = runner.invoke(app, ["secrets", "init"])
    assert second.output.count("kept (exists)") == 4
    assert (secrets / "fernet_key").read_bytes() == key

    (secrets / "langfuse_public_key").write_text("pk-lf-pasted")
    forced = runner.invoke(app, ["secrets", "init", "--force"])
    assert forced.output.count("created") == 2
    assert (secrets / "fernet_key").read_bytes() != key
    assert (secrets / "langfuse_public_key").read_text() == "pk-lf-pasted"  # never replaced
