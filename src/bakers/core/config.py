"""Config loading: YAML says what the system does, env says where it runs.

Everything is validated in `load_config`, which the CLI calls at startup,
so a bad file fails before any work starts.
"""

import re
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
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
    langfuse_url: str = "https://cloud.langfuse.com"  # keys: secrets/langfuse_{public,secret}_key


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _unique[T](items: list[T]) -> list[T]:
    if dupes := sorted({str(i) for i in items if items.count(i) > 1}):
        raise ValueError(f"listed twice: {dupes}")
    return items


def _regexes(patterns: list[str]) -> list[str]:
    for p in patterns:
        try:
            re.compile(p)
        except re.error as e:
            raise ValueError(f"keyword {p!r}: {e}") from e
    return patterns


class Role(_Strict):
    collections: list[str]
    agents: Annotated[list[str], AfterValidator(_unique)] = Field(min_length=1)
    default: str
    persona: Path
    # Fixed reply to small talk ("hi", "thanks"): what this role can ask about. Names only
    # this role's areas (SPEC §4).
    greeting: str = Field(min_length=1)
    secret_access: bool = False
    # False: every question starts at `default`, which must reach the role's other agents
    # (as delegates, or through their MCP mounts);
    # the router only decides whether to refuse (SPEC §4).
    route: bool = True

    @model_validator(mode="after")
    def _default_is_allowed(self) -> "Role":
        if self.default not in self.agents:
            raise ValueError(f"default agent {self.default!r} is not in agents {self.agents}")
        return self


class RolesFile(_Strict):
    roles: dict[str, Role] = Field(min_length=1)


class User(_Strict):
    name: str = Field(min_length=1)
    role: str
    password: str = Field(pattern=r"^\$2[aby]\$\d\d\$[./A-Za-z0-9]{53}$")  # bcrypt hash


class UsersFile(_Strict):
    users: dict[str, User] = Field(min_length=1)


class Flags(_Strict):
    """Switches (§6, §11). The baseline is every flag off."""

    # search_docs: dense + BM25 fused with RRF (§6), else dense only. Also makes ingest
    # write BM25 vectors. Off: the ablation (§13) found it doesn't help.
    hybrid: bool = False


class AppFile(_Strict):
    now: date
    # Per question, across delegations. 2 is the least that lets an agent call a tool and
    # still answer (the last request never offers tools).
    max_llm_requests: int = Field(ge=2)
    max_tokens: int = Field(gt=0)  # per LLM response (SPEC §11 token budget)
    timeout_s: float = Field(gt=0)  # per /chat question (SPEC §9)
    flags: Flags = Flags()


# MCP mounts on the server: /docs /sales /kitchen /secret (SPEC §3).
Mount = Literal["docs", "sales", "kitchen", "secret"]


class AgentSpec(_Strict):
    """One agent (SPEC §4). What it may use is cut down to the asking role in code."""

    description: str  # the delegate tool's description, for agents that call this one
    prompt: Path
    mcp: Annotated[list[Mount], AfterValidator(_unique)] = []
    delegates: Annotated[
        list[str], AfterValidator(_unique)
    ] = []  # agents it may call as tools, if the role has them too
    examples: list[str] = []  # router: questions this agent answers
    # router: a regex match routes here, before similarity
    keywords: Annotated[list[str], AfterValidator(_regexes)] = []


class RouterSpec(_Strict):
    # bge-m3 cosine similarity to an agent's closest example; below this the role's
    # default agent answers, at or above it the best agent does (or the refusal).
    min_similarity: float = Field(gt=0, lt=1)
    refusal: str  # fixed text; never names what other roles can see
    # Regexes for a whole message of small talk, checked first; the role's greeting answers.
    smalltalk: Annotated[list[str], AfterValidator(_regexes)] = []


class RewriteSpec(_Strict):
    """Follow-up rewrite (SPEC §9): previous question + new one → one standalone question."""

    prompt: Path
    max_tokens: int = Field(gt=0)  # a question is ~20 tokens


class AgentsFile(_Strict):
    router: RouterSpec
    rewrite: RewriteSpec
    agents: dict[str, AgentSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _delegation_is_a_dag(self) -> "AgentsFile":
        if "secret" in self.agents:  # a capability name: only `secret_access` grants it
            raise ValueError("no agent may be called 'secret'")
        for name, spec in self.agents.items():
            if unknown := sorted(set(spec.delegates) - set(self.agents)):
                raise ValueError(f"agent {name!r}: unknown delegates {unknown}")

        def walk(name: str, path: tuple[str, ...]) -> None:
            if name in path:
                raise ValueError(f"delegation cycle: {' → '.join((*path, name))}")
            for d in self.agents[name].delegates:
                walk(d, (*path, name))

        for name in self.agents:
            walk(name, ())
        return self


ModelRole = Literal["llm", "embed", "rerank"]


class ModelSpec(_Strict):
    """One GGUF, pinned by revision and content hash."""

    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    file: str = Field(pattern=r"^[\w.-]+\.gguf$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    # The chat template takes one system message only (Mistral's): the agent's prompt and the
    # persona are joined into it (SPEC §13, LLM candidates). Only read for the llm.
    one_system_message: bool = False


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
    agents: dict[str, AgentSpec]
    router: RouterSpec
    rewrite: RewriteSpec
    users: dict[str, User]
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
    agents_file = _read_yaml(settings.config_dir / "agents.yaml", AgentsFile)
    users = _read_yaml(settings.config_dir / "users.yaml", UsersFile).users
    app = _read_yaml(settings.config_dir / "app.yaml", AppFile)
    models = _read_yaml(settings.config_dir / "models.yaml", ModelsFile).models
    manifest = _read_yaml(settings.config_dir / "manifest.yaml", ManifestFile).files

    for name, role in roles.items():
        if not role.persona.is_file():
            raise ConfigError(f"roles.yaml: role {name!r}: persona file {role.persona} not found")
        if unknown := sorted(set(role.agents) - set(agents_file.agents)):
            raise ConfigError(f"roles.yaml: role {name!r}: agents not in agents.yaml: {unknown}")
        # An agent is reached through a delegate, or by having every MCP mount it has.
        entry = agents_file.agents[role.default]
        unreached = {
            a
            for a in role.agents
            if a != role.default
            and a not in entry.delegates
            and not set(agents_file.agents[a].mcp) <= set(entry.mcp)
        }
        if not role.route and unreached:
            raise ConfigError(
                f"roles.yaml: role {name!r}: route: false, but its default agent "
                f"{role.default!r} can't reach {sorted(unreached)}"
            )
    for name, user in users.items():
        if user.role not in roles:
            raise ConfigError(f"users.yaml: user {name!r}: unknown role {user.role!r}")
    for name, spec in agents_file.agents.items():
        if not spec.prompt.is_file():
            raise ConfigError(f"agents.yaml: agent {name!r}: prompt file {spec.prompt} not found")
    if not (rewrite := agents_file.rewrite.prompt).is_file():
        raise ConfigError(f"agents.yaml: rewrite: prompt file {rewrite} not found")

    return Config(
        settings=settings,
        roles=roles,
        agents=agents_file.agents,
        router=agents_file.router,
        rewrite=agents_file.rewrite,
        users=users,
        app=app,
        models=models,
        manifest=manifest,
    )
