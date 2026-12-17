# mise-sdg

[![CI](https://github.com/javier-abia/mise-sdg/actions/workflows/ci.yml/badge.svg)](https://github.com/javier-abia/mise-sdg/actions/workflows/ci.yml)

Role-aware "talk with your data" assistant for a bakery (SDG Group GenAI technical test).
Each of four roles asks questions in plain English about recipes, sales and company documents, and
gets a streamed answer that cites its sources. Everything runs locally on a 4 GB GPU.

**Mise** is the product, `bakers` the Python package and CLI. [SPEC.md](SPEC.md) is the full
design; this page is the short version for reviewers.

## Architecture
```mermaid
flowchart LR
  UI["ui: Streamlit (Mise)"] -->|JWT| API["api: FastAPI<br/>role from the JWT"]
  API --> RW["follow-up rewrite"] --> R{"router<br/>(no LLM)"}
  R -->|forbidden agent| X["fixed refusal"]
  R --> A["agent: retrieval · sales<br/>kitchen · assistant"]
  A --> LLM["llm: Qwen3-4B<br/>llama.cpp, GPU"]
  A -->|MCP + JWT| MCP["mcp: /docs /sales<br/>/kitchen /secret"]
  MCP --> QD[("Qdrant<br/>one collection per domain")]
  MCP --> DD[("DuckDB<br/>sales CSVs")]
  MCP --> RJ[("recipe JSON<br/>+ encrypted secret")]
  MCP --> ER["bge-m3 + reranker<br/>CPU"]
  ING["ingest (one-shot)"] --> QD & RJ
```

| Role | Demo user | Agents | Sees |
| --- | --- | --- | --- |
| baker | `ana` / `croissant` | retrieval, kitchen | recipes, food safety, general procedures |
| sales | `sam` / `receipts` | sales | sales and ratings |
| hr | `helen` / `rota` | retrieval | HR policies, general procedures |
| co-founder | `carla` / `cheesecake` | assistant → all of the above | everything, plus the secret recipe |

## How it runs
1. **Login.** The api returns a JWT. The role comes only from it, never from the request body.
2. **Follow-ups.** If the question follows another, one short LLM call rewrites it to stand alone
   ("and the brownie?" → "How much time do I need to make the brownie?"). No chat history is replayed.
3. **Routing.** bge-m3 similarity against example questions, limited to the role's agents. A
   question that only fits another role's agent gets a fixed refusal, never a generated one.
4. **Answer.** A PydanticAI agent with the role's persona calls its tools over MCP, at most 5 LLM
   requests per question. The MCP server checks the JWT again and maps role → collections itself,
   so the model can't widen access. Numbers (sales KPIs, scaled recipes, unit conversions) come
   from code; the model only picks the tool and summarises.
5. **Stream.** The api sends SSE events (`token`, `sources`, `artifact` for charts, `refusal`,
   `not_found`, `done`), and every question is one Langfuse trace, with the secret recipe masked
   before export.

## Where to look
| For | See |
| --- | --- |
| Access control (three layers, all in code) | SPEC §3, `config/roles.yaml`, `src/bakers/mcp/` |
| Ingestion, manifest and the trap documents | SPEC §5, `config/manifest.yaml`, `src/bakers/ingest/` |
| Agents, router, follow-ups | SPEC §4 and §9, `config/agents.yaml`, `prompts/`, `src/bakers/agents/` |
| Sales and kitchen tools | SPEC §7–8, `src/bakers/sales/`, `src/bakers/kitchen/` |
| Eval set, ablations, LLM comparison, latency | SPEC §13, `eval/questions.yaml`, `src/bakers/eval/` |
| Tests | `tests/` (`pytest -m unit` in CI; integration and live tests need the stack) |

## Results
From SPEC §13 (Qwen3-4B, GTX 1050 Ti):
- **Eval set:** 67 questions (47 dev, 20 test). Deterministic checks pass 47/47 on dev (tuned on)
  and **15/20 on test**, the honest number. The 5 test misses are listed in SPEC §13.
- **Retrieval:** dense + reranker, 100% hit@3 and MRR 0.974 on the 27 document questions. BM25
  didn't help and stays off.
- **LLM comparison:** Qwen3-4B 98% vs Ministral 3 3B 83% on dev; Qwen stays.
- **Latency:** p50 9.2 s per answer, mostly the CPU reranker (≈7 s on document questions); sales
  and kitchen answers start streaming in under 3 s (p50).
- **Ingestion agent:** alone 86% label accuracy; combined with the rules 97%, with 100% trap recall.

## Data
The test material lives in `docs/SDG_DSPractice_TechnicalTest_GenAI/` and is **git-ignored**
(it contains the confidential secret recipe). Copy it there before running anything.

## Development
```bash
uv sync                      # Python 3.12 + dev tools
uv run pre-commit install    # ruff, ty, pytest -m unit on commit
uv run bakers secrets init   # secrets/{jwt_secret,fernet_key}, empty langfuse_*_key (git-ignored)
uv run pytest -m unit
```
Config lives in `config/*.yaml` (what the system does) and env vars `BAKERS_*` (where it runs, see `.env.example`).
It is validated on every `bakers` command, so bad config fails before any work starts.

## Running the stack
Needs Docker with `nvidia-container-toolkit` (the `llm` service gets the GPU).
```bash
uv run bakers models pull    # GGUFs from config/models.yaml into models/, sha256-checked
docker compose up -d         # qdrant :6333, llm :8080 (GPU), embed :8081, rerank :8082, all on 127.0.0.1
docker compose ps            # wait for (healthy)
```
The same `up` runs `ingest` once (it indexes the dataset and writes `data/`), then starts `mcp`,
the api on `127.0.0.1:8000` and the UI on **http://127.0.0.1:8501**. Log in as one of the demo
users above. `curl 127.0.0.1:8000/ready` checks every backend; `uv run bakers ask --role sales
"best sellers last month?"` answers one question from the terminal (needs the `compose.dev.yaml`
override below for `mcp`).
Plan B, generator on the host instead of Docker: see `compose.host-llm.yaml`.

## Evals and tracing (Langfuse)
Create a free project on [cloud.langfuse.com](https://cloud.langfuse.com), then paste its API keys
into `secrets/langfuse_public_key` and `secrets/langfuse_secret_key`. The api traces every question
once they are there; the evals need them.
```bash
uv run bakers eval push                  # eval/questions.yaml → dataset bakers-eval
uv run bakers eval chat --split dev      # an experiment: one trace per item, checks as scores
uv run bakers eval judge logs/eval/chat-dev-….jsonl --queue 20   # judge_* scores + hand-grading queue
uv run bakers eval report logs/eval/judge-dev-….jsonl            # readable HTML: report-dev-….html
uv run bakers eval agreement logs/eval/judge-dev-….jsonl         # after grading hand_pass in the UI
```
`eval chat` on the host needs the MCP server, which `compose.yaml` keeps internal. For dev,
the `compose.dev.yaml` override publishes it on `127.0.0.1:9000` (the default `BAKERS_MCP_URL`),
and `--build` puts your current code in the image:
```bash
echo 'COMPOSE_FILE=compose.yaml:compose.dev.yaml' >> .env   # once; compose reads .env
docker compose up -d --build                                # after every code change
```
Or run it in compose, `docker compose --profile eval run --rm --build eval`. `eval judge` runs on the host (it needs `secrets/openrouter_key`).

Measured on the target box (GTX 1050 Ti, Qwen3-4B-Instruct-2507 Q4_K_M, `-c 4096`, KV q8_0, FA on):
the llm process peaks at 2836 MiB over a dev eval run, ~3.6 / 4 GiB with the desktop.
~320 t/s prompt, ~22 t/s generation. Latency by question group: SPEC §13, exp 2.

## Credits
Chat avatars and tab icon (`src/bakers/ui/assets/`) are from [Flaticon](https://www.flaticon.com),
used under the Flaticon License (free with attribution):
- [Apple pie](https://www.flaticon.com/free-icon/apple-pie_5242619) icons created by Magnific - Flaticon
- [Robot](https://www.flaticon.com/free-icons/robot) icons created by Magnific - Flaticon
