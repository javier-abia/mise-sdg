"""`bakers` CLI. Loads and validates config before any command runs."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from qdrant_client import QdrantClient

from bakers.core.config import Config, ConfigError, Domain, ManifestEntry, load_config
from bakers.core.models import ChecksumError, pull_model
from bakers.core.secrets import init_secrets
from bakers.ingest.chunk import Chunk, dedupe, doc_chunks, recipe_chunks
from bakers.ingest.index import Embedder, bm25, has_bm25, sync
from bakers.ingest.manifest import indexable, is_secret, write_proposed
from bakers.ingest.parse import discover, parse
from bakers.ingest.recipe import build, sold_products, write_public, write_secret
from bakers.ingest.rules import food_vocab, label
from bakers.kitchen.units import UNITS_FILE, read_units
from bakers.mcp.docs import TAU

if TYPE_CHECKING:
    from langfuse import Langfuse

    from bakers.eval.chat import Result as ChatResult
    from bakers.eval.questions import Item
    from bakers.ingest.agent import AgentLabel

app = typer.Typer(no_args_is_help=True, add_completion=False)
models_app = typer.Typer(no_args_is_help=True, help="Local GGUF models.")
eval_app = typer.Typer(no_args_is_help=True, help="The eval set (eval/questions.yaml).")
secrets_app = typer.Typer(no_args_is_help=True, help="Local secrets in secrets/.")
app.add_typer(models_app, name="models")
app.add_typer(secrets_app, name="secrets")
app.add_typer(eval_app, name="eval")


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


EVAL_FILE = Path("eval/questions.yaml")
Split = Annotated[str, typer.Option(help="dev | test | all")]


def _items(cfg: Config, split: str, group: str | None = None) -> list["Item"]:
    from bakers.eval.questions import load

    items = load(EVAL_FILE, set(cfg.roles), set(cfg.agents))
    return [i for i in items if split in ("all", i.split) and (group is None or i.group == group)]


def _out(cfg: Config, name: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    path = cfg.settings.logs_dir / "eval" / f"{name}-{stamp}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _langfuse(cfg: Config, *, required: bool = True) -> "Langfuse | None":
    """The Langfuse client with tracing on (SPEC §13 Monitoring). The evals need it."""
    from bakers.core import tracing

    try:
        return tracing.setup(cfg.settings, environment="eval", required=required)
    except tracing.TracingError as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(1) from e


def _need_bm25(qdrant: QdrantClient) -> None:
    """Hybrid runs against a dense-only index would quietly measure dense alone."""
    if not has_bm25(qdrant):
        typer.secho(
            "the index has no BM25 vectors: set `flags.hybrid: true` in config/app.yaml "
            "and run `bakers ingest` first",
            fg="red",
            err=True,
        )
        raise typer.Exit(1)


@eval_app.command("retrieval")
def eval_retrieval(
    ctx: typer.Context,
    split: Split = "dev",
    hybrid: Annotated[bool | None, typer.Option(help="Default: app.yaml's flag.")] = None,
) -> None:
    """Routing + search_docs on the eval set, no LLM (needs embed, rerank, Qdrant).
    Also sweeps τ (the not-found cut) over the scores it saw."""
    from bakers.agents.router import Router
    from bakers.eval import retrieval as ev
    from bakers.mcp.docs import Options, Reranker

    cfg: Config = ctx.obj
    s = cfg.settings
    items = _items(cfg, split)
    embed = Embedder(s.embed_url)
    router = Router(cfg.agents, cfg.router, embed)
    searcher = ev.Searcher(QdrantClient(url=s.qdrant_url), embed, Reranker(s.rerank_url))
    opts = Options(hybrid=cfg.app.flags.hybrid if hybrid is None else hybrid)
    if opts.hybrid:
        _need_bm25(searcher.qdrant)
    out = _out(cfg, f"retrieval-{split}")
    by_id = {i.id: i for i in items}
    typer.echo(f"{len(items)} items ({split}), hybrid={opts.hybrid} → {out}")

    def show(r: ev.Result) -> None:
        with out.open("a") as f:
            f.write(r.model_dump_json() + "\n")
        gold = bool(by_id[r.id].gold)
        mark = ("ok" if r.rank else "MISS") if r.searched and gold else ""
        route = "" if r.route_ok in (True, None) else f" route={r.route}"
        best = f" best={r.best:.2f}" if r.searched else ""
        typer.echo(f"  {r.id:12} {mark:4}{best}{route}")

    results = ev.run(items, cfg.roles, router, searcher, opts, show)
    sm = ev.summarise(results, items)
    typer.echo(
        f"\nhit@3 {_pct(sm.hit3)}  MRR {sm.mrr}  routing {_pct(sm.route_acc)}  "
        f"search p50 {sm.p50_ms} ms  (n={sm.n})"
    )
    if sm.leaks:
        typer.secho(f"forbidden documents retrieved: {sm.leaks}", fg="red")
    best = ev.best_tau(ev.sweep_tau(results, items))
    if best:
        typer.echo(
            f"τ: best {best.tau} (answerable kept {_pct(best.kept)}, "
            f"unanswerable rejected {_pct(best.rejected)}); current {TAU}"
        )


@eval_app.command("ablation")
def eval_ablation(ctx: typer.Context, split: Split = "test") -> None:
    """Retrieval ablation: dense → +BM25 → +rerank → +soft filters (hit@3, MRR, p50).
    Documents questions only; no LLM (needs embed, rerank, Qdrant, and an ingest with BM25:
    `flags.hybrid: true` in app.yaml, then `bakers ingest`)."""
    from bakers.agents.router import Router
    from bakers.eval import retrieval as ev
    from bakers.mcp.docs import Reranker

    cfg: Config = ctx.obj
    s = cfg.settings
    items = [i for i in _items(cfg, split) if i.gold and i.group != "followup"]
    embed = Embedder(s.embed_url)
    router = Router(cfg.agents, cfg.router, embed)
    searcher = ev.Searcher(QdrantClient(url=s.qdrant_url), embed, Reranker(s.rerank_url))
    _need_bm25(searcher.qdrant)
    out = _out(cfg, f"ablation-{split}")
    rows = {}
    for name, opts in ev.LADDER.items():
        typer.echo(f"{name}: {len(items)} items ({split})…")
        results = ev.run(items, cfg.roles, router, searcher, opts)
        with out.open("a") as f:
            for r in results:
                f.write(json.dumps({"pipeline": name, **r.model_dump()}) + "\n")
        rows[name] = ev.summarise(results, items)
    typer.echo(f"\n{ev.table(rows)}\n\nper item: {out}")


@eval_app.command("labelling")
def eval_labelling(
    ctx: typer.Context,
    agent: Annotated[bool, typer.Option(help="Also run the ingestion agent (needs llm).")] = True,
) -> None:
    """Rules vs ingestion agent vs combined, against config/manifest.yaml (SPEC §13)."""
    import asyncio

    from bakers.agents.build import llm
    from bakers.eval.labelling import score, table
    from bakers.ingest import agent as ia

    cfg: Config = ctx.obj
    docs = [parse(p) for p in discover(cfg.settings.dataset_dir / "Datasets")]
    vocab = food_vocab(docs)
    rules = {d.path.name: label(d, vocab) for d in docs}
    rows = {"rules": score(rules, cfg.manifest)}
    if agent:
        model = ia.build(llm(cfg.settings.llm_url, cfg.app.max_tokens))
        agent_labels, combined = {}, {}
        failed: list[str] = []
        out = _out(cfg, "labelling")
        for d in docs:
            name = d.path.name
            if rules[name].secret:  # never shown to any model (SPEC §3)
                agent_labels[name] = combined[name] = rules[name]
                continue
            try:
                got = asyncio.run(ia.ask(model, ia.Corpus(d, docs, vocab)))
            except Exception as e:  # one stuck file (e.g. out of requests) doesn't end the run
                failed.append(name)
                combined[name] = rules[name]  # no second opinion: the rules' label stands
                typer.echo(f"  {name:28} agent failed: {type(e).__name__}")
                with out.open("a") as f:
                    f.write(json.dumps({"file": name, "error": type(e).__name__}) + "\n")
                continue
            merged = ia.merge(rules[name], got, cfg.roles)
            agent_labels[name] = _as_entry(rules[name], got)
            combined[name] = merged.entry
            with out.open("a") as f:
                f.write(
                    json.dumps(
                        {"file": name, "agent": got.model_dump(), "diff": merged.disagreements}
                    )
                    + "\n"
                )
            mark = "" if not merged.disagreements else "  ≠ " + "; ".join(merged.disagreements)
            typer.echo(
                f"  {name:28} {got.include!s:5} {got.domain or '-':9} {got.confidence:.2f}{mark}"
            )
        rows |= {
            "agent": score(agent_labels, cfg.manifest),
            "combined": score(combined, cfg.manifest),
        }
        if failed:  # scored only on the files it labelled
            typer.echo(f"\nagent failed on {len(failed)}: {', '.join(failed)}")
    typer.echo(f"\n{table(rows)}")


def _as_entry(rules: ManifestEntry, got: "AgentLabel") -> ManifestEntry:
    """The agent's label alone, as an entry (rules' sha and doc_type) for scoring."""
    if not got.include or got.domain is None:
        return ManifestEntry(sha256=rules.sha256, include=False, reason=got.reason, flags=got.flags)
    doc_type = rules.doc_type or ("strategy" if got.domain == "strategy" else "reference")
    return ManifestEntry(
        sha256=rules.sha256,
        include=True,
        domain=got.domain,
        doc_type=doc_type,
        reason=got.reason,
        flags=got.flags,
    )


@eval_app.command("push")
def eval_push(ctx: typer.Context) -> None:
    """Create or update the Langfuse dataset from eval/questions.yaml (every item)."""
    from bakers.eval import langfuse as lfe

    cfg: Config = ctx.obj
    lf = _langfuse(cfg)
    assert lf is not None
    n = lfe.push(lf, _items(cfg, "all"))
    typer.echo(f"dataset {lfe.DATASET}: {n} items at {cfg.settings.langfuse_url}")


@eval_app.command("chat")
def eval_chat(
    ctx: typer.Context,
    split: Split = "dev",
    group: Annotated[str | None, typer.Option(help="Only this group.")] = None,
    prompt: Annotated[
        list[str] | None,
        typer.Option(help="Swap an agent's prompt for this run: agent=path (repeatable)."),
    ] = None,
    label: Annotated[
        str | None,
        typer.Option(help="Added to the run's file and Langfuse names."),
    ] = None,
) -> None:
    """Each item through /chat's whole path with the live LLM, then the deterministic checks.
    Needs the full stack (llm, embed, rerank, Qdrant, mcp)."""
    from bakers.agents.build import llm
    from bakers.agents.router import Router
    from bakers.api.chat import Chat, JsonLines
    from bakers.eval import chat as ev
    from bakers.eval import langfuse as lfe

    cfg: Config = _with_prompts(ctx.obj, prompt or [])
    s = cfg.settings
    lf = _langfuse(cfg)
    assert lf is not None
    items = _items(cfg, split, group)
    tag = "".join(f"-{Path(p.split('=', 1)[1]).stem}" for p in prompt or [])
    tag += f"-{label}" if label else ""
    out = _out(cfg, f"chat-{split}{tag}")
    log = out.with_suffix(".api.jsonl")
    router = Router(cfg.agents, cfg.router, Embedder(s.embed_url))
    chat = Chat(cfg, llm(s.llm_url, cfg.app.max_tokens), lambda: router, JsonLines(log))
    run_name = out.stem  # chat-<split>[-<prompt tags>][-<label>]-<stamp>
    prompts = {n: str(a.prompt) for n, a in cfg.agents.items()}
    meta = {"split": split, "group": group or "all", "llm": cfg.models["llm"].file} | prompts
    typer.echo(f"{len(items)} items ({split}) → {out}, Langfuse run {run_name}")

    def show(r: ev.Result) -> None:
        with out.open("a") as f:
            f.write(r.model_dump_json() + "\n")
        failed = [k for k, ok in r.checks.items() if not ok]
        status = "ok" if r.passed else f"FAIL {', '.join(failed)}"
        typer.echo(f"  {r.id:12} {r.total_ms or 0:>6} ms  {status}")

    secret = (s.secrets_dir / "jwt_secret").read_bytes()
    try:
        results, url = lfe.run_chat(lf, chat, items, secret, log, run_name, meta, show)
    except LookupError as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(1) from e
    lf.flush()
    typer.echo("")
    for name, (p, n) in sorted(ev.pass_rates(results).items()):
        typer.echo(f"  {name:20} {p}/{n}  {_pct(p / n)}")
    typer.echo(f"\nLangfuse: {url or '(no project url)'}")


@app.command()
def doctor() -> None:
    """Preflight checks before the demo."""
    _todo(25)


def _with_prompts(cfg: Config, swaps: list[str]) -> Config:
    """`cfg` with some agents' prompts swapped (prompt versions on dev, SPEC §13)."""
    agents = dict(cfg.agents)
    for swap in swaps:
        name, _, path = swap.partition("=")
        if name not in agents or not Path(path).is_file():
            typer.secho(f"--prompt {swap!r}: unknown agent or missing file", fg="red", err=True)
            raise typer.Exit(2)
        agents[name] = agents[name].model_copy(update={"prompt": Path(path)})
    return cfg.model_copy(update={"agents": agents})


JUDGE_MODEL = "openai/gpt-6-luna"
JUDGE_PROMPT = Path("prompts/judge.v2.md")


def _chat_results(path: Path) -> list["ChatResult"]:
    from bakers.eval.chat import Result

    return [Result.model_validate_json(line) for line in path.read_text().splitlines() if line]


@eval_app.command("judge")
def eval_judge(
    ctx: typer.Context,
    results: Annotated[Path, typer.Argument(help="A chat run: logs/eval/chat-*.jsonl.")],
    model: Annotated[str, typer.Option(help="OpenRouter model id.")] = JUDGE_MODEL,
    prompt: Annotated[Path, typer.Option(help="The judge's instructions.")] = JUDGE_PROMPT,
    queue: Annotated[
        int, typer.Option(help="Also put N answers in a Langfuse annotation queue to grade.")
    ] = 0,
) -> None:
    """Grade a chat run with the LLM judge on OpenRouter (key: secrets/openrouter_key).
    Verdicts go to logs/eval/judge-*.jsonl and, as judge_* scores, to each Langfuse trace."""
    from bakers.eval import judge as ev
    from bakers.eval import langfuse as lfe

    cfg: Config = ctx.obj
    lf = _langfuse(cfg)
    assert lf is not None
    key_file = cfg.settings.secrets_dir / "openrouter_key"
    if not key_file.is_file():
        typer.secho(f"{key_file} missing: the judge runs on OpenRouter", fg="red", err=True)
        raise typer.Exit(1)
    items = {i.id: i for i in _items(cfg, "all")}
    runs = _chat_results(results)
    out = results.with_name(results.name.replace("chat-", "judge-", 1))
    out.unlink(missing_ok=True)
    if not any(r.tool_results for r in runs):
        typer.secho(
            "this run has no tool results (made before they were recorded): the judge can't "
            "check recipe or sales facts. Re-run `bakers eval chat` for a fair grade.",
            fg="yellow",
        )
    personas = {name: role.persona.read_text() for name, role in cfg.roles.items()}
    judge = ev.Judge(ev.openrouter(model, key_file.read_text().strip()), prompt, personas)
    typer.echo(f"{len(runs)} answers, judge {model} ({prompt.name}) → {out}")

    def show(g: ev.Graded) -> None:
        with out.open("a") as f:
            f.write(g.model_dump_json() + "\n")
        v = g.verdict
        if v and g.trace_id:
            lfe.post_verdict(lf, g.trace_id, v, model)
        status = "ERROR " + (g.error or "") if v is None else ("pass" if v.passed else "FAIL")
        typer.echo(f"  {g.id:12} {status}  {v.reason if v else ''}")

    graded = ev.grade(judge, items, runs, show)
    typer.echo("")
    for name, (p, n) in ev.pass_rates(graded).items():
        typer.echo(f"  {name:12} {p}/{n}  {_pct(p / n if n else None)}")
    lf.flush()
    if not any(r.trace_id for r in runs):
        typer.secho("this run has no Langfuse traces: scores stayed local", fg="yellow")
    elif queue:
        name = results.stem.replace("chat-", "hand-", 1)
        qid, n = lfe.queue(lf, name, runs, queue)
        project = lf._get_project_id() or "-"
        typer.echo(
            f"\nannotation queue {name} ({n} traces): {cfg.settings.langfuse_url}"
            f"/project/{project}/annotation-queues/{qid}\n"
            f"grade hand_pass on each, then `bakers eval agreement {out}`"
        )


@eval_app.command("report")
def eval_report(
    ctx: typer.Context,
    judged: Annotated[
        Path, typer.Argument(help="The judge run (logs/eval/judge-*.jsonl) or its chat run.")
    ],
) -> None:
    """A readable HTML report of a judge run: question, expected, answer, checks and the
    judge's reason, one card each. Written next to the run as report-*.html."""
    from bakers.eval.judge import Graded
    from bakers.eval.report import render

    cfg: Config = ctx.obj
    if judged.name.startswith("chat-"):
        judged = judged.with_name(judged.name.replace("chat-", "judge-", 1))
    if not judged.is_file():
        chat = judged.with_name(judged.name.replace("judge-", "chat-", 1))
        typer.secho(f"{judged} missing: run `bakers eval judge {chat}` first", fg="red", err=True)
        raise typer.Exit(1)
    results = judged.with_name(judged.name.replace("judge-", "chat-", 1))
    if not results.is_file():
        typer.secho(f"{results} missing: the report needs the chat run too", fg="red", err=True)
        raise typer.Exit(1)
    graded = [Graded.model_validate_json(x) for x in judged.read_text().splitlines() if x]
    runs = _chat_results(results)
    trace_url = None
    if any(r.trace_id for r in runs) and (lf := _langfuse(cfg, required=False)):
        project = lf._get_project_id()
        if project:
            trace_url = f"{cfg.settings.langfuse_url}/project/{project}/traces/{{trace_id}}"
    items = {i.id: i for i in _items(cfg, "all")}
    out = judged.with_name(judged.name.replace("judge-", "report-", 1)).with_suffix(".html")
    out.write_text(render(results.stem, items, runs, graded, trace_url))
    typer.echo(f"{out}  (open it in a browser)")


@eval_app.command("agreement")
def eval_agreement(
    ctx: typer.Context,
    judged: Annotated[Path, typer.Argument(help="The judge run: logs/eval/judge-*.jsonl.")],
) -> None:
    """How often the judge agrees with the hand grades (`hand_pass` in Langfuse)."""
    from bakers.eval import langfuse as lfe
    from bakers.eval.judge import Graded
    from bakers.eval.judge import agree as compare

    lf = _langfuse(ctx.obj)
    assert lf is not None
    graded = [Graded.model_validate_json(x) for x in judged.read_text().splitlines() if x]
    marks = lfe.hand_marks(lf, {g.id: g.trace_id for g in graded if g.trace_id})
    agree, n, differ = compare(dict(marks), graded)
    typer.echo(f"agreement {agree}/{n}  {_pct(agree / n if n else None)}")
    if differ:
        typer.echo(f"differ: {', '.join(differ)}")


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
    """Create secrets/jwt_secret and secrets/fernet_key if missing, and empty
    secrets/langfuse_{public,secret}_key to paste the Langfuse keys into."""
    cfg: Config = ctx.obj
    for name, created in init_secrets(cfg.settings.secrets_dir, force=force).items():
        status = "created" if created else "kept (exists)"
        typer.echo(f"{cfg.settings.secrets_dir / name}: {status}")
