"""Config loading: YAML says what the system does, env says where it runs.

Everything is validated in `load_config`, which the CLI calls at startup,
so a bad file fails before any work starts.
"""

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Config is missing or invalid. The message names the file and the field."""


class Settings(BaseSettings):
    """Where things run. Read from env vars prefixed `BAKERS_` and from `.env`."""

    model_config = SettingsConfigDict(env_prefix="BAKERS_", env_file=".env", extra="ignore")

    # Relative paths resolve against the working directory (the repo root).
    config_dir: Path = Path("config")
    secrets_dir: Path = Path("secrets")
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    logs_dir: Path = Path("logs")
    dataset_dir: Path = Path("docs/SDG_DSPractice_TechnicalTest_GenAI")

    qdrant_url: str = "http://localhost:6333"
    llm_url: str = "http://localhost:8080"
    embed_url: str = "http://localhost:8081"
    rerank_url: str = "http://localhost:8082"
    mcp_url: str = "http://localhost:9000"
    api_url: str = "http://localhost:8000"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Role(_Strict):
    collections: list[str]
    agents: list[str] = Field(min_length=1)
    default: str
    persona: Path
    secret_access: bool = False

    @model_validator(mode="after")
    def _default_is_allowed(self) -> "Role":
        if self.default not in self.agents:
            raise ValueError(f"default agent {self.default!r} is not in agents {self.agents}")
        return self


class RolesFile(_Strict):
    roles: dict[str, Role] = Field(min_length=1)


class Flags(_Strict):
    """Efficiency switches (§11). The baseline is every flag off."""

    answer_cache: bool = False


class AppFile(_Strict):
    now: date
    max_llm_requests: int = Field(gt=0)
    flags: Flags = Flags()


ModelRole = Literal["llm", "embed", "rerank"]


class ModelSpec(_Strict):
    """One GGUF, pinned by revision and content hash."""

    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    file: str = Field(pattern=r"^[\w.-]+\.gguf$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ModelsFile(_Strict):
    """Keys are the compose services that load them: models/<key>.gguf."""

    models: dict[ModelRole, ModelSpec] = Field(min_length=3)


Domain = Literal["bakery", "hr", "general", "strategy"]
Flag = Literal[
    "non_food",
    "off_topic",
    "confidential",
    "injection",
    "pii",
    "duplicate",
    "conflicting_versions",
    "llm_boilerplate",
    "parse_failure",
]
DocType = Literal["recipe", "procedure", "policy", "reference", "strategy"]


class ManifestEntry(_Strict):
    """One dataset file (SPEC §5). Keyed by file name in `config/manifest.yaml`."""

    # The reviewed bytes. A file swapped in under an approved name is denied.
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    domain: Domain | None = None
    doc_type: DocType | None = None  # payload field, for filtered search (SPEC §5)
    include: bool
    reason: str
    flags: list[Flag] = []
    # Index only these versions (`Document ID: X`) of a file that holds several.
    parts: list[str] | None = None
    # The secret recipe: never indexed, parsed to recipe JSON and encrypted (ROL-04/07).
    secret: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> "ManifestEntry":
        if self.include and (self.domain is None or self.doc_type is None):
            raise ValueError("an included file needs a domain and a doc_type")
        if not self.include and (self.domain or self.doc_type or self.parts):
            raise ValueError("an excluded file has no domain, doc_type or parts")
        if self.secret and (self.include or "confidential" not in self.flags):
            raise ValueError("a secret file is excluded and flagged confidential")
        return self


class ManifestFile(_Strict):
    files: dict[str, ManifestEntry]

    @model_validator(mode="after")
    def _unique_doc_ids(self) -> "ManifestFile":
        # doc_id is the file stem; two files sharing one would mix up citations.
        stems = [Path(n).stem for n in self.files]
        if dupes := sorted({s for s in stems if stems.count(s) > 1}):
            raise ValueError(f"file names share a stem (doc_id): {dupes}")
        return self


class Config(_Strict):
    settings: Settings
    roles: dict[str, Role]
    app: AppFile
    models: dict[ModelRole, ModelSpec]
    manifest: dict[str, ManifestEntry]


def _read_yaml[T: BaseModel](path: Path, model: type[T]) -> T:
    if not path.is_file():
        raise ConfigError(f"{path}: file not found")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    try:
        return model.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"{path}: {e}") from e


def load_config(settings: Settings | None = None) -> Config:
    settings = settings or Settings()
    roles = _read_yaml(settings.config_dir / "roles.yaml", RolesFile).roles
    app = _read_yaml(settings.config_dir / "app.yaml", AppFile)
    models = _read_yaml(settings.config_dir / "models.yaml", ModelsFile).models
    manifest = _read_yaml(settings.config_dir / "manifest.yaml", ManifestFile).files

    for name, role in roles.items():
        if not role.persona.is_file():
            raise ConfigError(f"roles.yaml: role {name!r}: persona file {role.persona} not found")

    return Config(settings=settings, roles=roles, app=app, models=models, manifest=manifest)
