import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bakers.cli import app
from bakers.core.config import ConfigError, Settings, load_config

pytestmark = pytest.mark.unit
REPO = Path(__file__).parent.parent
runner = CliRunner()


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the repo's config, used from the repo root (persona paths are repo-relative)."""
    monkeypatch.chdir(REPO)
    dst = tmp_path / "config"
    shutil.copytree(REPO / "config", dst)
    monkeypatch.setenv("BAKERS_CONFIG_DIR", str(dst))
    return dst


def test_committed_config_is_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    cfg = load_config(Settings(_env_file=None))
    assert set(cfg.roles) == {"baker", "sales", "hr", "cofounder"}
    assert [r for r, role in cfg.roles.items() if role.secret_access] == ["cofounder"]


def test_default_agent_must_be_allowed(config_dir: Path) -> None:
    roles = config_dir / "roles.yaml"
    roles.write_text(roles.read_text().replace("default: sales\n", "default: kitchen\n"))
    with pytest.raises(ConfigError, match="default agent 'kitchen'"):
        load_config()


def test_unrouted_role_needs_a_default_that_reaches_its_agents(config_dir: Path) -> None:
    roles = config_dir / "roles.yaml"
    roles.write_text(
        roles.read_text().replace(
            "persona: prompts/persona/baker.md\n",
            "persona: prompts/persona/baker.md\n    route: false\n",
        )
    )
    with pytest.raises(ConfigError, match=r"route: false.*can't reach \['kitchen'\]"):
        load_config()


def test_unknown_key_is_rejected(config_dir: Path) -> None:
    (config_dir / "app.yaml").write_text("now: 2025-06-13\nmax_llm_requests: 5\ntypo: 1\n")
    with pytest.raises(ConfigError, match="typo"):
        load_config()


def test_missing_persona_is_rejected(config_dir: Path) -> None:
    roles = config_dir / "roles.yaml"
    roles.write_text(roles.read_text().replace("persona/hr.md", "persona/nope.md"))
    with pytest.raises(ConfigError, match=r"nope\.md"):
        load_config()


def test_cli_fails_fast_on_bad_config(config_dir: Path) -> None:
    (config_dir / "roles.yaml").unlink()
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 2
    assert "roles.yaml: file not found" in result.output


def test_env_overrides_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAKERS_QDRANT_URL", "http://qdrant:6333")
    assert Settings(_env_file=None).qdrant_url == "http://qdrant:6333"


def test_model_without_pinned_revision_is_rejected(config_dir: Path) -> None:
    models = config_dir / "models.yaml"
    text = models.read_text()
    models.write_text(text.replace("a06e946bb6b655725eafa393f4a9745d460374c9", "main"))
    with pytest.raises(ConfigError, match=r"models\.llm\.revision"):
        load_config()


def test_role_agent_must_exist(config_dir: Path) -> None:
    roles = config_dir / "roles.yaml"
    roles.write_text(roles.read_text().replace("agents: [sales]", "agents: [sales, hr_bot]"))
    with pytest.raises(ConfigError, match="hr_bot"):
        load_config()


def test_missing_agent_prompt_is_rejected(config_dir: Path) -> None:
    agents = config_dir / "agents.yaml"
    agents.write_text(agents.read_text().replace("prompts/sales.v1.md", "prompts/nope.md"))
    with pytest.raises(ConfigError, match=r"nope\.md"):
        load_config()


def test_delegation_cycle_is_rejected(config_dir: Path) -> None:
    agents = config_dir / "agents.yaml"
    text = agents.read_text().replace("mcp: [docs]", "mcp: [docs]\n    delegates: [kitchen]")
    agents.write_text(text)
    with pytest.raises(ConfigError, match="delegation cycle"):
        load_config()


def test_bad_router_keyword_is_rejected(config_dir: Path) -> None:
    agents = config_dir / "agents.yaml"
    agents.write_text(agents.read_text().replace(r"- \bscale\b", "- '(scale'"))
    with pytest.raises(ConfigError, match="keyword"):
        load_config()


def test_bad_smalltalk_pattern_is_rejected(config_dir: Path) -> None:
    agents = config_dir / "agents.yaml"
    agents.write_text(agents.read_text().replace("  smalltalk:\n", "  smalltalk:\n    - '(hi'\n"))
    with pytest.raises(ConfigError, match="smalltalk"):
        load_config()


def test_role_without_greeting_is_rejected(config_dir: Path) -> None:
    roles = config_dir / "roles.yaml"
    lines = roles.read_text().splitlines(keepends=True)
    roles.write_text("".join(line for line in lines if "greeting:" not in line))
    with pytest.raises(ConfigError, match="greeting"):
        load_config()


def test_duplicate_delegate_is_rejected(config_dir: Path) -> None:
    agents = config_dir / "agents.yaml"
    agents.write_text(agents.read_text().replace("[retrieval]", "[retrieval, retrieval]"))
    with pytest.raises(ConfigError, match="listed twice"):
        load_config()


def test_agent_named_secret_is_rejected(config_dir: Path) -> None:
    agents = config_dir / "agents.yaml"
    agents.write_text(agents.read_text().replace("  assistant:", "  secret:"))
    with pytest.raises(ConfigError, match="'secret'"):
        load_config()


def test_user_with_unknown_role_is_rejected(config_dir: Path) -> None:
    users = config_dir / "users.yaml"
    users.write_text(users.read_text().replace("role: hr,", "role: admin,"))
    with pytest.raises(ConfigError, match="unknown role 'admin'"):
        load_config()


def test_plaintext_password_is_rejected(config_dir: Path) -> None:
    users = config_dir / "users.yaml"
    text = users.read_text()
    users.write_text(text.replace(text.split("password: ")[1].split(" }")[0], "croissant"))
    with pytest.raises(ConfigError, match="password"):
        load_config()
