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
uv run bakers secrets init   # secrets/jwt_secret, secrets/fernet_key (git-ignored)
uv run pytest -m unit
```
Config lives in `config/*.yaml` (what the system does) and env vars `BAKERS_*` (where it runs, see `.env.example`).
It is validated on every `bakers` command, so bad config fails before any work starts.
