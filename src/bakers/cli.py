"""`bakers` CLI. Loads and validates config before any command runs."""

from typing import Annotated, NoReturn

import typer
from qdrant_client import QdrantClient

from bakers.core.config import Config, ConfigError, Domain, load_config
from bakers.core.models import ChecksumError, pull_model
from bakers.core.secrets import init_secrets
from bakers.ingest.chunk import Chunk, dedupe, doc_chunks, recipe_chunks
from bakers.ingest.index import Embedder, bm25, sync
from bakers.ingest.manifest import indexable, is_secret, write_proposed
from bakers.ingest.parse import discover, parse
from bakers.ingest.recipe import build, sold_products, write_public, write_secret
from bakers.ingest.rules import food_vocab, label
from bakers.kitchen.units import UNITS_FILE, read_units

app = typer.Typer(no_args_is_help=True, add_completion=False)
models_app = typer.Typer(no_args_is_help=True, help="Local GGUF models.")
secrets_app = typer.Typer(no_args_is_help=True, help="Local secrets in secrets/.")
app.add_typer(models_app, name="models")
app.add_typer(secrets_app, name="secrets")


@app.callback()
def main(ctx: typer.Context) -> None:
    """Mise: role-aware bakery assistant."""
    try:
        ctx.obj = load_config()
    except ConfigError as e:
        typer.secho(f"config error: {e}", fg="red", err=True)
        raise typer.Exit(2) from e


def _todo(issue: int) -> NoReturn:
    typer.secho(f"not implemented yet (see #{issue})", fg="yellow", err=True)
    raise typer.Exit(1)


@app.command()
def ingest(
    ctx: typer.Context,
    index: Annotated[bool, typer.Option(help="Chunk and index into Qdrant.")] = True,
) -> None:
    """Parse, label, write recipe JSON, then chunk and index into Qdrant."""
    cfg: Config = ctx.obj
    datasets = cfg.settings.dataset_dir / "Datasets"
    key_file = cfg.settings.secrets_dir / "fernet_key"
    if not key_file.is_file():
        typer.secho(f"{key_file} missing: run `bakers secrets init`", fg="red", err=True)
        raise typer.Exit(1)
    docs = [parse(p) for p in discover(datasets)]
    vocab = food_vocab(docs)
    for doc in docs:
        indexed = "index" if indexable(cfg.manifest, doc) is not None else "skip"
        color = "red" if doc.template == "fail" else None
        typer.secho(
            f"{doc.path.name:28} {doc.parser:10} template: {doc.template:5} {indexed}", fg=color
        )

    out = cfg.settings.data_dir / "manifest.proposed.yaml"
    diffs = write_proposed(out, {d.path.name: label(d, vocab) for d in docs}, cfg.manifest)
    typer.echo(f"\nwrote {out}: {len(diffs)} disagreement(s) with config/manifest.yaml")
    for name, lines in diffs.items():
        for line in lines:
            typer.secho(f"  {name}: {line}", fg="yellow")

    # The secret must be encrypted from the reviewed bytes, or ingest fails (not skips).
    secret_names = {n for n, e in cfg.manifest.items() if e.secret}
    found = {d.path.name for d in docs if is_secret(cfg.manifest, d)}
    if missing := sorted(secret_names - found):
        typer.secho(f"secret file missing or changed since review: {missing}", fg="red", err=True)
        raise typer.Exit(1)

    # convert_units reads 028's tables from data/, as the mcp service never sees the dataset.
    reviewed = [d for d in docs if (e := cfg.manifest.get(d.path.name)) and e.sha256 == d.sha256]
    units = [u for d in reviewed if (u := read_units(d.doc_id, d.text))]
    if len(units) != 1:
        typer.secho(f"expected 1 reviewed unit table workbook, found {len(units)}", fg="red")
        raise typer.Exit(1)
    cfg.settings.data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.settings.data_dir / UNITS_FILE).write_text(units[0].model_dump_json(indent=2) + "\n")
    typer.echo(f"\nunit tables from {units[0].source} → {cfg.settings.data_dir / UNITS_FILE}")

    sold = sold_products(datasets / "bakery_sales_data.csv")
    recipes_dir = cfg.settings.data_dir / "recipes"
    files: dict[str, tuple[Domain, list[Chunk]]] = {}
    typer.echo(f"\nrecipe JSON in {recipes_dir}:")
    for doc in docs:
        if is_secret(cfg.manifest, doc):
            recipe = build(doc.doc_id, doc.text, sold)
            key = key_file.read_bytes()
            paths = write_secret(cfg.settings.data_dir / "secret", key, recipe, doc.text)
            # Logs never see the secret's content: names and a count only (SPEC §3).
            names = ", ".join(p.name for p in paths)
            typer.echo(f"  {doc.path.name}: encrypted → {names}, {len(recipe.review)} to review")
            continue
        text = indexable(cfg.manifest, doc)
        entry = cfg.manifest.get(doc.path.name)
        if text is None or entry is None or entry.domain is None or entry.doc_type is None:
            continue
        if entry.doc_type != "recipe":
            chunks = doc_chunks(doc.doc_id, doc.path.name, entry.domain, entry.doc_type, text)
            files[doc.path.name] = (entry.domain, dedupe(chunks))
            continue
        if doc.template != "pass":
            continue
        recipe = build(doc.doc_id, text, sold)
        chunks = recipe_chunks(doc.path.name, entry.domain, text, recipe)
        files[doc.path.name] = (entry.domain, dedupe(chunks))
        write_public(recipes_dir, recipe)
        sold_note = f" (sold as {recipe.sold_product})" if recipe.sold_product else ""
        typer.echo(f"  {doc.doc_id}: {recipe.product}{sold_note}")
        for line in recipe.review:
            typer.secho(f"    review: {line}", fg="yellow")

    if index:
        _index(cfg, files)


def _index(cfg: Config, files: dict[str, tuple[Domain, list[Chunk]]]) -> None:
    if empty := sorted(s for s, (_, chunks) in files.items() if not chunks):
        typer.secho(f"no chunks from approved files: {empty}", fg="red", err=True)
        raise typer.Exit(1)
    qdrant = QdrantClient(url=cfg.settings.qdrant_url)
    model = cfg.models["embed"].sha256  # a new embedder reindexes everything
    hybrid = cfg.app.flags.hybrid  # BM25 vectors only when search uses them
    sparse = bm25 if hybrid else None
    report = sync(qdrant, Embedder(cfg.settings.embed_url), files, model, sparse=sparse)
    typer.echo(f"\nqdrant {cfg.settings.qdrant_url} ({'dense + BM25' if hybrid else 'dense'}):")
    for source, n in report.indexed.items():
        typer.echo(f"  {source}: {n} chunks → {files[source][0]}")
    for source in report.removed:
        typer.secho(f"  {source}: removed (no longer approved)", fg="yellow")
    total = sum(len(c) for _, c in files.values())
    typer.echo(
        f"indexed {len(report.indexed)}, unchanged {len(report.skipped)}, "
        f"removed {len(report.removed)} ({total} chunks in {len(files)} files)"
    )


@app.command()
def mcp(
    ctx: typer.Context,
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 9000,
) -> None:
    """Serve the MCP tools over HTTP: /docs /sales /kitchen /secret."""
    import uvicorn

    from bakers.mcp.server import build_app, default_deps

    cfg: Config = ctx.obj
    uvicorn.run(build_app(cfg, default_deps(cfg)), host=host, port=port)


@app.command()
def api(
    ctx: typer.Context,
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:
    """Serve the HTTP API: /auth/login, /me, /chat (SSE), /health, /ready."""
    import uvicorn

    from bakers.api.app import default_app

    uvicorn.run(default_app(ctx.obj), host=host, port=port)


@app.command()
def ui(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8501,
) -> None:
    """Serve Mise, the Streamlit UI (talks to the API at BAKERS_API_URL)."""
    import sys
    from importlib.util import find_spec

    from streamlit.web import cli as streamlit

    spec = find_spec("bakers.ui.app")  # not imported: the module is the page itself
    script = spec.origin if spec else None
    assert script, "bakers.ui.app not found"
    sys.argv = ["streamlit", "run", script, "--server.address", host, "--server.port", str(port)]
    streamlit.main()


@app.command()
def ask(
    ctx: typer.Context,
    question: str,
    role: Annotated[str, typer.Option(help="Ask as this role.")] = "baker",
    user: Annotated[str, typer.Option(help="User name for the token and the audit log.")] = "cli",
) -> None:
    """Route one question and answer it with the role's agents (needs mcp, llm, embed)."""
    import asyncio

    from bakers.agents.build import build_agents, llm, run
    from bakers.agents.router import Router
    from bakers.core.auth import Identity, issue_token

    cfg: Config = ctx.obj
    if role not in cfg.roles:
        typer.secho(f"unknown role {role!r}: {', '.join(cfg.roles)}", fg="red", err=True)
        raise typer.Exit(2)
    s = cfg.settings
    route = Router(cfg.agents, cfg.router, Embedder(s.embed_url)).route(question, cfg.roles[role])
    score = f" {route.score:.2f}" if route.score is not None else ""
    typer.secho(f"route: {route.agent or '-'} ({route.reason}{score})", fg="cyan", err=True)
    if route.agent is None:
        smalltalk = route.reason == "smalltalk"
        typer.echo(cfg.roles[role].greeting if smalltalk else cfg.router.refusal)
        return
    # Same token the API will issue at login: the MCP server checks it on every call.
    token = issue_token((s.secrets_dir / "jwt_secret").read_bytes(), Identity(user, role))
    agents = build_agents(cfg, cfg.roles[role], llm(s.llm_url, cfg.app.max_tokens))
    answer = asyncio.run(
        run(agents, route.agent, question, token, cfg.roles[role].persona, cfg.app.max_llm_requests)
    )
    typer.echo(answer.text)
    meta = f"agent: {answer.agent}, delegations: {answer.delegations}, partial: {answer.partial}"
    typer.secho(meta, fg="cyan", err=True)


@app.command("eval")
def eval_() -> None:
    """Run the eval set."""
    _todo(17)


@app.command()
def doctor() -> None:
    """Preflight checks before the demo."""
    _todo(25)


@models_app.command("pull")
def models_pull(ctx: typer.Context) -> None:
    """Download the models in config/models.yaml into models/ and check their sha256."""
    cfg: Config = ctx.obj
    for role, spec in cfg.models.items():
        typer.echo(f"{role}: {spec.repo}/{spec.file} …")
        try:
            status = pull_model(role, spec, cfg.settings.models_dir)
        except ChecksumError as e:
            typer.secho(f"{role}: {e}", fg="red", err=True)
            raise typer.Exit(1) from e
        typer.echo(f"{role}: {status}")


@secrets_app.command("init")
def secrets_init(
    ctx: typer.Context,
    force: Annotated[bool, typer.Option(help="Overwrite existing secrets.")] = False,
) -> None:
    """Create secrets/jwt_secret and secrets/fernet_key if missing."""
    cfg: Config = ctx.obj
    for name, created in init_secrets(cfg.settings.secrets_dir, force=force).items():
        status = "created" if created else "kept (exists)"
        typer.echo(f"{cfg.settings.secrets_dir / name}: {status}")
