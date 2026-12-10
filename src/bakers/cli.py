"""`bakers` CLI. Loads and validates config before any command runs."""

from typing import Annotated, NoReturn

import typer

from bakers.core.config import Config, ConfigError, load_config
from bakers.core.models import ChecksumError, pull_model
from bakers.core.secrets import init_secrets
from bakers.ingest.manifest import indexable, write_proposed
from bakers.ingest.parse import discover, parse
from bakers.ingest.rules import food_vocab, label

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
def ingest(ctx: typer.Context) -> None:
    """Parse, label and index the dataset. For now: parse, label, propose a manifest (#5)."""
    cfg: Config = ctx.obj
    docs = [parse(p) for p in discover(cfg.settings.dataset_dir / "Datasets")]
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
