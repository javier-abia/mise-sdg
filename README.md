# mise-sdg

[![CI](https://github.com/javier-abia/mise-sdg/actions/workflows/ci.yml/badge.svg)](https://github.com/javier-abia/mise-sdg/actions/workflows/ci.yml)

Role-aware "talk with your data" assistant for a bakery (SDG Group GenAI technical test).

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

Measured on the target box (GTX 1050 Ti, Qwen3-4B-Instruct-2507 Q4_K_M, `-c 2048`, KV q8_0, FA on):
model 2376 MiB + KV 153 MiB + compute 79 MiB on the GPU; a full 2048-token request
peaks at 3322 / 4096 MiB VRAM with the desktop running. ~290 t/s prompt, ~21 t/s generation.

## Credits
Chat avatars and tab icon (`src/bakers/ui/assets/`) are from [Flaticon](https://www.flaticon.com),
used under the Flaticon License (free with attribution):
- [Apple pie](https://www.flaticon.com/free-icon/apple-pie_5242619) icons created by Magnific - Flaticon
- [Robot](https://www.flaticon.com/free-icons/robot) icons created by Magnific - Flaticon
