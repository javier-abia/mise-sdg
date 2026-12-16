# Mise: spec

Role-aware "talk with your data" assistant for a bakery (SDG Group GenAI technical test).
**Mise** is the product name. The Python package and CLI are **`bakers`**, because `mise` clashes with the mise dev tool.

This file says **what to build**. The full reasoning, the discarded options and the slide material are kept outside the repo, in the design notes. Requirement IDs (`ROL-04`, `AGT-02`…) refer to the test PDF's requirements.

---

## 1. Goals and constraints

**Goals**
- Four roles (baker, sales, HR, co-founder). Each role sees only its own data, and **code** enforces that, never the LLM.
- At least 3 agents with their own tools, reached over MCP: **retrieval**, **sales**, **kitchen**. The co-founder also gets an **assistant** agent, and ingestion uses an offline agent.
- Everything runs locally with open models. Answers stream, cite their sources, and are near-real-time on the target hardware.
- Behaviour lives in config files (YAML and prompts), not in code.
- Quality and speed are measured, not just claimed: an eval set, ablations, an LLM comparison and latency from the eval runs.

**Non-goals**
- Full multi-turn memory (EXT-01), scheduled ingestion (EXT-02), monitoring (EXT-06) and voice. These are extensions, added only after the core works. Follow-ups are rewritten to stand alone from the last question instead of replaying the chat history (§9).
- The HR feature (ROL-03) is **designed on slides, not built**. HR gets the plain document chat.
- No ACP/A2A, no text-to-SQL, no ingredient substitutions, no HyDE or multi-query.
- The repo is built to be **read** by reviewers, not run by them.

**Target hardware (sizes everything)**
| Part | Spec | Consequence |
| --- | --- | --- |
| GPU | GTX 1050 Ti, 4 GB, Pascal sm_61; the desktop already uses ~0.7 GB | Generator only. CUDA 12 images only (CUDA 13 dropped Pascal) |
| CPU | i5-8400, 6 cores | Embedder, reranker |
| RAM | 16 GB, ~8 GB free | No MoE models |

**Language:** English only, for the UI, the corpus, the eval set and the demo.

---

## 2. Architecture

```mermaid
flowchart TD
  UI["ui: Streamlit (Mise)"] -->|"JWT, server side"| API["api: FastAPI<br/>verify JWT → role"]
  API --> R{"Router<br/>bge-m3 similarity + keyword overrides<br/>(only agents the role allows)"}
  R -->|"confident match to a forbidden agent"| X["fixed refusal (no LLM)"]
  R --> E["Entry agent (PydanticAI, in-process)"]
  E -->|"agents as tools, role-checked"| E
  E -->|"MCP over HTTP + JWT header"| MCP["mcp: /docs /sales /kitchen /secret"]
  MCP --> QD[("qdrant<br/>bakery · hr · general · strategy")]
  MCP --> DD[("DuckDB in memory<br/>over the CSVs")]
  MCP --> RJ[("recipe JSON<br/>+ encrypted secret")]
  MCP --> EMB["embed: bge-m3 (CPU)"]
  MCP --> RR["rerank: bge-reranker-v2-m3 (CPU)"]
  E --> LLM["llm: llama-server, ~4B Q4_K_M (GPU)"]
  ING["ingest (one-shot)"] --> QD
  ING --> RJ
```

| Piece | Choice | Reason |
| --- | --- | --- |
| LLM runtime | `llama-server` (llama.cpp), dense ~3–4B Q4_K_M, fully on the GPU | Fits in 4 GB. In RAG the retrieved documents carry the knowledge, so a small model is enough |
| Embedder / reranker | bge-m3 / bge-reranker-v2-m3, GGUF on `llama-server`, CPU | Leaves the GPU to the generator. Same API as the LLM |
| Orchestration | PydanticAI | Validated output with automatic retries (the 4B model needs them), built-in MCP. The flow never loops back, so no graph framework is needed |
| Tools | One MCP server over HTTP, with sub-servers mounted per agent | Clear security boundary. The tools don't depend on the framework |
| Agent ↔ agent | In-process delegation (agents as tools) | One author, one process, one GPU slot, so a protocol would add nothing. Exposing an agent over A2A later only needs a thin wrapper |
| Vector store | Qdrant, **one collection per domain**, dense (+ reranker); dense + BM25 hybrid with RRF behind a flag, off (§13) | Payload filters, a dashboard, and local hybrid search to experiment with. Chroma has no local hybrid search |
| Tabular data | DuckDB in memory over the original CSVs | `read_csv`, `regexp_extract`, date functions. No separate ETL |
| Backend / UI | FastAPI + SSE / Streamlit | Typed streaming events. Streamlit chat primitives |

---

## 3. Roles and access control

**Rule: the LLM never decides access.** There are three layers, and all of them are enforced in code:

| Layer | Where | Blocks |
| --- | --- | --- |
| Identity | FastAPI verifies the JWT on every request. The role comes **only** from the token | Forged or edited roles. There is no `role` field in any request body |
| Capability | Router and per-role toolsets built from `roles.yaml` | Agents and tools the role lacks. They are never registered, so the model can't call them |
| Data | The MCP server reads the JWT (HTTP header, never the prompt) and maps role → collections | Reading other collections. Any `collection` argument from the model is ignored |

```yaml
# config/roles.yaml
roles:
  baker:     { collections: [bakery, general],               agents: [retrieval, kitchen],                   default: retrieval, persona: prompts/persona/baker.md }
  sales:     { collections: [],                              agents: [sales],                                default: sales,     persona: prompts/persona/sales.md }
  hr:        { collections: [hr, general],                   agents: [retrieval],                            default: retrieval, persona: prompts/persona/hr.md }
  cofounder: { collections: [bakery, hr, general, strategy], agents: [assistant, retrieval, sales, kitchen], default: assistant, persona: prompts/persona/cofounder.md, secret_access: true, route: false }
```

- The persona only sets tone and vocabulary (ROL-06). It grants no access.
- **Delegation is role-checked:** an agent can call another agent only if the role allows that agent. For example, the baker's kitchen agent can call retrieval but never sales.
- **Secret recipe (ROL-04/07):**
  - Never in Qdrant. The text and the recipe JSON are Fernet-encrypted at rest.
  - Readable only through `/secret/get_secret_recipe`. That path is attached only when `secret_access: true`, and the MCP server checks the role again.
  - Kept out of the logs and the memory. The only log entry is an audit line (`secret accessed by <user> at <ts>`).
- The kitchen tools can't read the secret recipe (no scaling), so there is only one way to read it.
- **Refusals** never mention what other roles can see.

**Demo users** (`config/users.yaml`, bcrypt hashes): `ana` baker · `sam` sales · `helen` hr · `carla` cofounder. The credentials are shown on the login page. JWTs expire after 8 h, with no refresh tokens.

---

## 4. Agents

Each agent is defined in config (`config/agents.yaml`: system prompt, MCP paths, output type, router examples), not as a class. Adding an agent or a role means editing YAML.

| Agent | Reached by | Tools | Notes |
| --- | --- | --- | --- |
| retrieval (AGT-02) | baker, hr, co-founder | `/docs`: `search_docs` | See §6 |
| sales (AGT-03) | sales, co-founder | `/sales`: `get_sales`, `get_ratings`, `sales_report` | See §7 |
| kitchen (AGT-04, custom) | baker, co-founder | `/kitchen`: `get_recipe`, `scale_recipe`, `convert_units`, `find_by_allergen`; may delegate to retrieval | All the maths happens in the tools |
| assistant | co-founder (entry agent) | `/sales` and `/kitchen` tools directly; retrieval as a tool (`ask_retrieval`); `/secret`: `get_secret_recipe` | Cross-area questions ("Lemonade ratings + its recipe: what should we fix?"). Asking the sales and kitchen agents cost 2 requests each, so cross-area answers ran out of budget; retrieval stays a delegate for its citation rules |
| ingestion (offline) | nobody (ETL only) | in-process, read-only (§5) | Not on MCP. No chat role can reach it |

**Why agents.** An agent is one area: a focused prompt and the fewest tools. Roles are built from agents. An agent asks another only when the other does reasoning it shouldn't repeat, or keeps bulky text out of its context. Today only retrieval qualifies (its chunks and citation rules). Where a tool only returns data, the caller uses the MCP tool directly. A/B on Qwen3-4B: each delegation cost ~2 requests and 10–15 s, and cut cross-area answers short. Full reasoning in the design notes.

**Router.** It filters to the role's agents first. It then matches the question with bge-m3 against ~5–10 example questions per agent, plus keyword overrides ("for N people", "in grams" → kitchen). There is no LLM call.
- Small talk ("hi", "thanks!", "what can you do?") gets the role's fixed `greeting` (`config/roles.yaml`), checked before everything else.
- The router sees the question after the follow-up rewrite (§9): "and the brownie?" routes as "How much time do I need to make the brownie?", not on its own two words.
- A confident match to a forbidden agent gets a fixed refusal.
- A low-confidence match goes to the role's `default` agent.
- Implementation notes:
  - An agent's score is its best cosine to one of its examples. Confident means at least `router.min_similarity` (0.6 in `config/agents.yaml`). On bge-m3, off-topic questions (jokes, weather) score ≤ 0.56, and in-scope ones ≥ 0.63 when they reach the right agent.
  - The role's own best agent answers if it clears the bar, even when a forbidden agent scores higher. Examples overlap ("are the rolls rated well?" sits near kitchen's examples too), so a question is refused only when none of the role's agents fits, and some other agent does.
  - Keyword overrides apply to the role's own agents only. A forbidden agent's keyword proves nothing ("pay scale" is no recipe), so similarity decides.
  - A role with `route: false` (the co-founder) still gets the refusal check, but every question it may ask starts at its `default` agent, which must reach the role's other agents. A cross-area question routed to one specialist can only answer half of it (an A/B run sent "brownie sales and allergens" to sales, which had no allergens).
  - A delegate tool is `ask_<agent>`, described by the agent's `description`.
  - Small talk is `router.smalltalk` in `config/agents.yaml`: regexes anchored at both ends, so a greeting that carries a question ("hi, how long does the dough rest?") still routes. The API streams the role's `greeting` as the answer, then `done` with `agent: null`, and logs `outcome: smalltalk`, `requests: 0`. Without it, greetings scored ≤ 0.55 and went to the default agent, and a documents-only agent could only answer "not found" (#50). The greeting is per role, never built from agent descriptions, so it names only that role's areas (like the refusal). Greetings are not similarity examples: off-topic questions sit just under `min_similarity`, and a greeting example would pull short real questions.

**Limits.**
- At most **5 LLM requests per question** (PydanticAI `UsageLimits`). When the limit is hit, the agent answers with what it has and `partial: true`.
  - The budget is shared by every delegation. Every agent above the current one still has to answer, so one request per level is held back.
  - An agent loses its tools when its next request would leave no room for its own answer.
  - A delegate runs only if one tool call, its answer and its caller's answer still fit. Otherwise the caller gets a "no steps left" note. With 5 requests, one level of delegation fits (kitchen → retrieval), but two levels don't.
  - Delegates run one at a time, so a model asking three agents at once can't overspend.
- **Final answer = the entry agent's output, with the role's persona in its system prompt.** There is no separate composer call (see §14).
- **Plan B (documented, not built unless needed):** if the 4B model picks tools badly, replace the entry agents with fixed code plans.

---

## 5. Ingestion

`bakers ingest` runs as a one-shot compose service. It is idempotent: a content hash per file means unchanged files are skipped. **Default deny:** a file that isn't in the manifest, or has `include: false`, is never indexed.

```mermaid
flowchart LR
  F["Datasets/"] --> H{"hash changed?"} -->|yes| P["parse"] --> V{"template check"}
  V -->|fail| P2["pdftotext fallback / flag"] --> L
  V -->|ok| L["label: rules + ingestion agent<br/>(stricter wins)"]
  L --> MP["manifest.proposed.yaml"] --> HU{"human approves"} --> M["config/manifest.yaml"]
  M --> J["recipe JSON"] & C["chunks → bge-m3 → Qdrant"]
```

### Manifest (DAT-02/03)
`config/manifest.yaml` is **committed**. It is the reviewed artefact and the evidence for DAT-03. Each entry is `file → {sha256, domain, doc_type, include, reason, flags}`.

| Files | Domain | Include | Reason |
| --- | --- | --- | --- |
| 001–005, 008–026 (24 recipes) | `bakery` | yes | Core content for bakers |
| 029 (`file_29.docx`), 030, 031 | — | **no** | Fake recipes: engine parts in the recipe template |
| 006, 007 | — | **no** | Off-topic NLP papers, ~40% of all words. They would crowd real content out of retrieval |
| 027 | `strategy` | yes | Virality report for executives → co-founder only |
| 034 | `general` | yes | Fire evacuation plan for all personnel |
| 035 | `bakery` | yes | Food safety manual. Drop its table of contents when chunking |
| 036 | `bakery` | yes, **`ING-REP-001` only** | Two conflicting versions in one file. `NUTR-ALL-001` contains LLM boilerplate and wrong values |
| 032, 033 | `hr` | yes | Dress code, vacation policy |
| 028 (xlsx) | — | not embedded | Data for `convert_units` |
| `SDG_SECRET_CAKE_RECIPE.pdf` | — | never indexed | Parsed to recipe JSON, then encrypted |

Don't rely on the `file_0NN` naming pattern (`file_29.docx` breaks it).

### Parsing
- **pdf/docx/xlsx:** AnyDoc (`firecrawl-anydoc`). **md/txt:** read directly. Normalise headings, because AnyDoc outputs `##` for PDFs but `**bold**` for docx.
- **Template check** on every recipe: all 7 sections present and in order (Ingredients, Preparation time, Utensils needed, Preparation instructions, Number of servings, Nutritional information, Allergen information).
  - If the check fails, re-parse with `pdftotext`; if that also fails, flag the file.
  - This is known to catch 008 and 011.
- Remove duplicate chunks by content hash, within each document. For 022 (the whole recipe twice) the recipe reader already keeps only the first copy; the hash is a backstop.

### Recipe JSON (rules + Pydantic, no LLM)
```json
{
  "doc_id": "file_002", "product": "Lemon Pie", "sold_product": "Lemon Pie",
  "ingredients": [{"group": "For the pastry", "qty": 250, "qty_max": null, "unit": "g", "name": "plain flour", "note": "plus extra for dusting"}],
  "servings": {"min": 8, "max": 8, "unit": "servings"},
  "time": {"active_min": {"min": 35, "max": 35}, "inactive_min": {"min": 90, "max": 90}},
  "utensils": ["Rolling pin"], "steps": ["..."],
  "nutrition": {"calories_kcal": {"min": 350, "max": 450}},
  "allergens": {"contains": ["gluten", "eggs", "milk"], "may_contain": [], "conditional": [{"allergen": "nuts", "if": "using almond extract"}]},
  "review": []
}
```
- Allergens use the **EU-14** names. Lines that don't parse go to the `review` list, never to an LLM.
- Times are ranges in minutes, because some recipes give one ("4-8 hours").
- Output: `data/recipes/<doc_id>.json`, plus 028's conversion tables in `data/units.json` (§8). The secret recipe goes to `data/secret/recipe.{json,md}.fernet` (key: `secrets/fernet_key`); its plaintext never touches the disk or the logs.
- `sold_product` links the 6 recipes of products the shop sells to the sales data. Cheesecake has no public recipe: it is the secret one.

### Chunking and payload
- **Recipes:** one chunk per template section, prefixed with the title ("Lemon Pie — Allergen information: …"). A section over the budget (long instructions) is split by line, each piece keeping the prefix.
- **Long documents:** split by heading, small sections packed together, at most ~250 tokens per chunk. Tokens are bounded offline at 2.5 characters per token (bge-m3 measures 0.21–0.40 tokens per character here). `page` stays empty: the parsers give no page numbers.
- **Idempotency:** Qdrant is the only index state. Each point carries `index_hash` (its file's chunks + the embedder's sha256). Every run first deletes, in every collection, points whose hash isn't wanted there (changed, moved or unapproved files, leftovers of a crash), then indexes files whose points aren't all present.
- **Payload fields:** `doc_id`, `source`, `domain`, `doc_type` (recipe|procedure|policy|reference|strategy), `product`, `section`, `allergens` (contains), `may_contain` (may contain + conditional; an allergen-safety filter checks both), `page`, `chunk_index`, `content_hash`, `index_hash`, `text`. `section` is the template section for recipes, the first heading in the chunk for other documents.
- **Payload indexes** on `doc_type`, `product`, `section`, `allergens`, `may_contain` (plus `source`, `index_hash` for sync).
- **Named vectors:** `dense` (bge-m3). `bm25` (sparse, generated by Qdrant with `qdrant/bm25`, `modifier: idf`) is written only with `flags.hybrid` on; the collections always declare it, so switching needs no schema change. The flag is part of `index_hash`, so changing it and re-running `bakers ingest` reindexes everything.

### Ingestion agent (ROL-09)
- Runs offline on the same generator, one document per run, at most ~5 steps.
- **Read-only tools:** `get_outline`, `read_section` (≤400 tokens), `find_similar`, `check_ingredients` (share of the ingredients found in the 028/036 food list).
- **Output:** `{domain, include, flags[], reason, confidence}`. The flags are `non_food`, `off_topic`, `confidential`, `injection`, `pii`, `duplicate`, `conflicting_versions`, `llm_boilerplate` and `parse_failure`.
- **Rules and the agent always both run.** Any exclusion or flag from either one stands, disagreements are highlighted, and a human approves the result.
- **Implementation** (`bakers.ingest.agent`): the tools run in-process on the parsed text (`check_ingredients` is the rules' own food-share check). When both include a file but disagree on the domain, the domain fewer roles can read wins (strategy < hr/bakery < general), so a merge never widens access. The secret file is never shown to the agent: the rules mark it first.
- **Experiment:** `bakers eval labelling [--no-agent]` scores rules, agent and combined against `config/manifest.yaml` (label accuracy, trap recall, flags found) and logs each disagreement. The rules score 100/100/100: gold was reviewed against them, so the agent's value shows in what it adds, not in the rules' row.

---

## 6. Retrieval (`/docs`)

`search_docs(query: str, product?: str, section?: str, doc_type?: str)`

1. Validate the arguments. An unknown `product` gets a `ModelRetry` listing the valid ones. Keyword rules add missing filters (e.g. "allergens" → `section`).
2. For each collection the role allows: dense query, top ~20 per collection.
   With `flags.hybrid` in `config/app.yaml`: dense + BM25 prefetch with RRF fusion instead. Off, as the ablation (§13) found BM25 doesn't help and costs a multi-collection miss. It stays for the ablation and a later cross-collection fusion fix; turning it on needs `bakers ingest` to write the BM25 vectors.
3. **Soft filters:** if fewer than 3 hits come back, retry without the quality filters. The role → collection boundary is never relaxed.
4. Remove duplicates on `(doc_id, chunk_index)`, rerank the best **10** candidates together, keep the **top 3**. The cut is for latency: bge-reranker on 2 CPU threads takes ~0.5 s per chunk, so all ~60 candidates would take ~30 s. Filtered hits enter the pool before soft-filter hits.
   - Implementation note: the MCP server raises a `ToolError` (it can't raise PydanticAI's `ModelRetry`). The agent sees it as a tool error and retries.
   - The "keyword rules" fill `section` only when the question names a known product, so a general question is never narrowed to recipe sections.
   - Soft filters drop `section` and `doc_type` only. An explicit or mentioned `product` stays, so a follow-up about one recipe never returns another.
5. If the best reranker score is below **τ** (tuned on the dev split), return a fixed **"not found"** with no LLM call.
6. Sort the kept chunks by `doc_id`, so the prompt prefix stays stable for prefix caching.

**Follow-ups (#51):** retrieval never sees a follow-up as asked. The API rewrites it first to stand alone (§9), so "how long does it take?" arrives as "How long does it take to make the lemon pie?" and names its product like any other question.

Answers cite sources as `[doc_id §section]`.
Prompts are versioned: `prompts/retrieval.v1.md`, `v2`, …
- v1: answer from the context only, otherwise say "not found"; cite sources; ≤5 sentences; one few-shot example.
- v2: v1, plus `product` only when the question names one. Questions come alone (no chat history), so "how long does it take?" gets "Which product do you mean?", not a guess. That reply is not `not_found`.
- v3: v2, but `query` keeps the question's own words (the model otherwise sent only the product name, and missed the section). v2's "Which product do you mean?" wording is kept as is: rewording it made the model guess a product again (2 of 5 runs). It still answers a follow-up the rewrite couldn't complete, or one asked with no context.

---

## 7. Sales (`/sales`)

**DuckDB** in memory, loaded at MCP startup from the original CSVs with explicit types. It exposes two views:
- `sales`
- `reviews`, with product and price extracted by regex

**Code computes every number and renders the tables.** The LLM picks the tool and the arguments, then writes a 2–3 sentence summary. It never retypes a number.

| Tool | Returns |
| --- | --- |
| `get_sales(period, product?, group_by?, compare?)` | revenue, units, orders, AOV. `group_by`: month\|product\|time_of_sale\|payment. `compare`: yoy\|previous |
| `get_ratings(period, product?, group_by?)` | avg rating, % positive (4–5), % negative (1–2) |
| `sales_report(period)` | KPIs per product, product mix, rating × revenue quadrant, what went up or down, price history |

- **"Now" = 2025-06-13** (the last date in the data). Every answer states the period it used.
- **`period`** is parsed by code. Valid values: `2024`, `2024-Q3`, `2024-05`, `last_month`, `ytd`, `all`.
- **Comparisons are always like-for-like.** For example, 2025 vs 2024 compares Jan 1 → Jun 13 in both years. Partial periods return `partial: true` plus the number of days covered.
  - A full unit compares with the whole unit before it (March → all of February). A clipped one compares the same days (Jun 1–13 → May 1–13).
  - When the earlier window starts before the data (Apr 2022), both sides are trimmed to the same days. The pair goes under `compare.now` / `compare.before` with its own totals, and the headline `totals` stay the period that was asked for.
- **Every period is clipped to the data** (2022-04-01 → now), so `2025` and `ytd` are the same window.
- **Products** are matched case-insensitively against the 7 product names. An invalid value gets a `ModelRetry` listing the valid options.
- **Quadrants:** rating ≥ 4.0 counts as good; revenue above the median of the 7 products counts as high.
  - star = good, high
  - fix = bad, high
  - keep = good, low
  - review = bad, low
- **Null columns:** `time_of_sale` and `payment` are 20% / 11% null. They are only available as a `group_by`, always with a "% unknown" figure.
- **Ratings, not sentiment:** reviews use the star rating only. The review text is generated from the rating, so sentiment analysis would add nothing.
- **Reviews:** 119 of 2,390 have no text, so they have no product. They count only in unfiltered totals.
- **Price history** lists every price each product had up to the period end, so a rise just before the period still shows.
- Tools return JSON. The API turns that JSON into Markdown tables plus an `artifact` event for charts. `artifact` is always a list of `{chart, x, y, rows}`, where `rows` names a key of the same result.
- DuckDB queries use one cursor each: FastMCP runs sync tools on a thread pool, and a shared connection mixes results across calls.

---

## 8. Kitchen (`/kitchen`)

| Tool | Behaviour |
| --- | --- |
| `get_recipe(product)` | Recipe JSON (public recipes only), plus `time.total_min` = active + inactive, so the model reads the total instead of adding it (#64) |
| `scale_recipe(doc_id, servings)` | When the recipe gives a serving range, it scales from the **lower** end and says so |
| `convert_units(qty, from_unit, to_unit, ingredient?)` | Uses all 3 sheets of 028 (US volume → mL, cup → g for 17 ingredients, oz → g). A cups → grams request for an ingredient outside the table is **refused** |
| `find_by_allergen(allergen, exclude=True)` | Excluding an allergen drops every recipe that lists it under contains, may contain **or** conditional. The answer names what was dropped and why |

- **Recipes** are read from `data/recipes/` only. Ingest never writes the secret there, so the kitchen can't return or scale it. A recipe is found by title, sold product or `doc_id`; an unknown one gets a `ToolError` listing the titles.
- **Scaling** multiplies `qty` and `qty_max`. Ingredients with no quantity ("icing sugar, to dust") are named in `note`.
- **028** is read at ingest into `data/units.json` (the mcp service never sees the dataset), by table headers, not by file name. Only the 1-unit volume rows are used ("1/3 cup = 80 mL" is rounded). 1 oz = 1 lb / 16, so 8 oz gives the sheet's 227 g, not 8 × 28.
- **Volume ↔ weight** always goes through the cup table. An ingredient matches a row only when its words are the row's words plus state words ("unsalted butter" → Butter, "ground almonds" → Almonds (ground)). A different ingredient that shares a word ("peanut butter", "almond extract") gets no row and `status: refused`. Two rows left ("almonds": whole or ground) is a `ToolError`. UK names map to the US rows ("plain flour" → All-Purpose Flour). Each result cites the sheets it used (`file_028 §Cup Conversion`).
- **Allergens** accept EU-14 names or common words for them ("dairy" → milk, "almonds" → nuts). A recipe whose allergen sentence ingest couldn't place (`review`) is dropped too, as `unreviewed`.
- `qty` and `servings` must be positive. Results keep 2 decimals, or 3 significant figures below 1.

---

## 9. API

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| POST | `/auth/login` | — | Returns a JWT |
| GET | `/me` | JWT | name, role, the role's agents |
| POST | `/chat` | JWT | `{question, context?, conversation_id?}` → SSE stream. Stateless: the client sends back the `context` from the last `done` (Follow-ups, below). `conversation_id` is accepted but unused (saved chats are out of scope for v1) |
| GET | `/health` | — | Liveness |
| GET | `/ready` | — | Checks the 3 llama-servers, MCP and Qdrant |

**SSE events**
| Event | Payload |
| --- | --- |
| `status` | progress text ("searching recipes…") |
| `token` | answer text |
| `sources` | `[{doc_id, title, section, collection, score, text}]`, or a source line for kitchen/sales/secret answers |
| `artifact` | table or chart JSON |
| `not_found` / `refusal` | — |
| `done` | `{agent, partial, context}` |
| `error` | message |

- Request timeout: ~60 s.
- Timings, tool calls and token counts go to **JSON-lines logs** (`logs/`), not to the API.
- There is no document download endpoint.

**Follow-ups (EXT-01, carried context, #51)**

A follow-up like "how much time do I need to make it?", or "and the brownie?" after it, needs the turn before: the product, or what was asked about it. It doesn't need the whole chat, so the API carries the last question and rewrites the new one to stand alone:

```
context = {question?: str}    # the last question, as answered (~20 tokens)
```

```mermaid
sequenceDiagram
  UI->>API: {question, context?}
  API->>LLM: rewrite(previous, question)
  LLM-->>API: standalone question
  API->>API: route(standalone)
  API->>Agent: standalone question
  API-->>UI: done {context: {question: standalone}}
```

| Turn | Asked | Rewritten to (and carried) |
| --- | --- | --- |
| 1 | Tell me the lemon pie recipe. | — (no context) |
| 2 | how much time do I need to make it? | How much time do I need to make the lemon pie? |
| 3 | and the brownie? | How much time do I need to make the brownie? |
| 4 | what is the fire procedure? | What is the fire procedure? (unchanged) |

- **The rewrite** (`prompts/rewrite.v1.md`, `rewrite:` in `config/agents.yaml`) is one LLM call with no tools and `temperature: 0`, made only when a context came in and the question isn't small talk. Its prompt is three rules and three examples: fill in only what the new question leaves out, a named product replaces the old one, an unrelated question stays as it is. Router and agent see only the result, so it routes and searches like a question asked in full.
- **Cost:** ~255 prompt + ~13 output tokens, **0.35–0.9 s** on the GTX 1050 Ti (12 live calls). A first question pays nothing.
- **Fails safe.** If the call fails, or returns something that isn't one line of question size (empty, several lines, an answer), the question goes on as asked, so the worst case is the old "Which product do you mean?". The log line records `rewrite: {question, ms, tokens}` (`question: null` on failure).
- **Held by the client.** `done` returns it, and the next `/chat` sends it back. The API drops whatever fails validation (a non-string, empty or over 500 characters, an unknown field), never a 422. Refusals and small talk return it unchanged. The context only ever changes what is *asked*; access stays in the tools, so a forged one reaches nothing the role can't already reach.
- **Only the user's words.** The rewrite sees the two questions and nothing else, and the context is the question as answered. Answers and tool results are never in either, so the secret recipe stays out of the memory (§3).

Why a rewrite, not the full history or carried fields:

| | Full history | Carried `product` (first cut) | Rewrite |
| --- | --- | --- | --- |
| Tokens in the answer prompt | ~300 per turn, up to ~1.3k more with tool results | ~10 | 0 (the question is just complete) |
| Extra calls | none | none | 1 short one, follow-ups only |
| "and the brownie?" | yes | lost what was asked | yes |
| "how long to bake?" (no pronoun) | yes | missed (regex gate) | yes |
| Router on a short follow-up | bare words | bare words | full question |
| Secret recipe | sits in the history | names only | questions only |

The first cut carried `product` only, with a regex deciding which questions got a `("it" = X)` note. It lost what the earlier question asked ("and the brownie?" no longer knew it was about time), missed back-references the regex didn't list, and the router still saw the bare follow-up.

The cost: a follow-up that depends on the earlier *answer* ("the second step you mentioned") isn't covered, and a 4B rewrite can misread one (it is logged, and the live tests cover a follow-up, a topic switch, an unrelated question and "it" with no context). The target is short chats with straight answers, so that is accepted. The eval has two-turn items for it (§13).

Left for later (next steps): showing the rewritten question in the UI ("answering: …"), and saved conversations (#44).

---

## 10. UI (Mise)

`src/bakers/ui/` (`bakers ui`), themed by `.streamlit/config.toml`. The look came from a throwaway prototype, removed once ported.
- **Palette:** cream `#FBF6EE`, crust `#9C5A2B`, flour `#F2E8D9`, rye sidebar `#2E2219`, accent `#E0B589`.
- **Fonts:** Fraunces for headings, Inter for body text.
- **Sidebar:** user, role badge, the role's agents, **New chat** (clears the turns and the context, keeps the login), logout. The UI sends the last answered turn's context (§9) with the next question and doesn't show it; a failed answer has none, so the one before it carries on.
- **Answers:**
  - The inline `[doc_id §section]` markers stay in the text.
  - A collapsed **Sources (n)** expander holds one card per source: title, section, collection badge, score, chunk text.
  - The secret recipe gets a red **Restricted** badge.
  - A small caption under each answer: the agent that answered and the time from sending to `done`, measured in the UI (`Sales · 4.2 s`).
- **States:**
  - not_found: neutral box
  - refusal: amber box
  - partial: a note under the answer
  - error: red box + Retry
- **Charts** are drawn from the `artifact` JSON:
  - `sales_report`: revenue line chart plus a labelled Altair quadrant scatter (dashed cut-off lines, quadrant names in the corners)
  - `get_sales` with `group_by`: a bar chart
- The JWT stays in `st.session_state`, and Streamlit calls the API server-side with httpx. No CORS.

---

## 11. Efficiency

```bash
llama-server -m <gen>.gguf -ngl 99 -c 4096 --parallel 1 --cache-type-k q8_0 --cache-type-v q8_0 -fa   # llm, GPU
llama-server -m bge-m3-q8_0.gguf --embeddings -ngl 0 -t 2                                            # embed, CPU
llama-server -m bge-reranker-v2-m3-q8_0.gguf --reranking -ngl 0 -t 2                                 # rerank, CPU
```

- **Token budget:** ~300 system + ~750 chunks (3 × ~250) + question (rewritten to stand alone on a follow-up, §9), `max_tokens: 300` (`config/app.yaml`). No chat history goes into the prompt. A docs answer fits in 2048, but agent runs don't: a recipe from `get_recipe` is up to ~1.3k tokens, and the secret recipe tool returns JSON plus the full text. So the context is `-c 4096`, which costs ~140 MiB of VRAM (the llm peaks at 2836 MiB over an eval run, ~3.6 of 4 GiB with the desktop; §13 exp 3).
- **KV cache q8_0:** needed to fit next to the desktop's VRAM use.
- **Prefix caching** (`cache_prompt`, on by default). Prompt order: stable system prompt → chunks sorted by `doc_id` → question.
- **No answer cache in v1** (#21). Invalidating it and keeping the secret out of it add risk and things to defend, for a speedup the demo doesn't need. llama.cpp's prefix cache already covers the repeated system prompt. It goes on the "next steps" slide.
- Speed is reported from the eval runs (TTFT and total time per item, p50/p90) plus the VRAM and tokens/s measured on the target box (README). There is no per-flag benchmark ladder: next steps.
- `--cache-reuse` stays off: not measured.

---

## 12. Config, package and deployment

**Config (ARC-09)**
| Kind | Where |
| --- | --- |
| What the system does | `config/{roles,agents,users,models,app,manifest}.yaml`, `prompts/` |
| Where it runs | env vars via pydantic-settings, `.env.example` committed |
| What it guards | `secrets/` (git-ignored, compose `secrets:`): `jwt_secret` → api, mcp · `fernet_key` → mcp, ingest · `openrouter_key` → eval only · `langfuse_{public,secret}_key` → api, eval |

All config is validated at startup, so bad config fails fast.

**Package:** `src/bakers/{core,api,agents,mcp,ingest,sales,kitchen,eval,ui}`, Python 3.12, managed with uv.
**CLI:** `bakers ingest | eval | models pull | secrets init`.
- `models pull` reads `config/models.yaml` (HF repo, file, revision, sha256) and downloads into `models/` (git-ignored).
- Before the demo: `docker compose ps` all healthy, `/ready`, then one question per role by hand (it also warms the router and llama-server's prompt cache). A `bakers doctor` command is a next step.

**Compose:** one `bakers` image (a different `command` per service) plus the llama.cpp `server-cuda` image (CUDA 12, pinned; **never** `cuda13`).
| Service | Notes |
| --- | --- |
| `qdrant` | named volume; `127.0.0.1:6333` for the dashboard |
| `llm` / `embed` / `rerank` | llama.cpp; `llm` gets the GPU via `nvidia-container-toolkit` |
| `mcp` | internal only (`compose.dev.yaml` publishes `127.0.0.1:9000` for the host-side CLI) |
| `ingest` | one-shot. The dataset is mounted read-only here and only here. It writes `data/` (recipe JSON, encrypted secret, hash state) |
| `api` | `127.0.0.1:8000`; waits for the services it needs to be healthy and for `ingest` to finish successfully |
| `ui` | `127.0.0.1:8501` |
| `eval` | `--profile eval` only |

- Long-running services have health checks and `restart: unless-stopped`; the llama services and Qdrant get a `mem_limit`.
- **Plan B:** `compose.host-llm.yaml` runs the generator on the host instead of in Docker.

**Quality (QUA-01):**
- ruff (lint + format), ty, pre-commit.
- **GitHub Actions CI:** ruff, ty, `pytest -m unit`, image build. There is no CD: `docker compose up` on the one GPU box is the deployment.
- The data analysis (inventory, the Lemonade/Cheesecake story, the document traps) is presented on the slides, not in a notebook.

---

## 13. Testing, evaluation and experiments

**Tests**
| Tier | Needs | Covers |
| --- | --- | --- |
| `unit` | nothing | KPIs match the inventory, period parser, like-for-like dates, recipe JSON parsing, role → toolset registration, manifest default-deny |
| `integration` | Qdrant + MCP | role → collection filtering, `/secret` rejects non-co-founders, forged JWT → 401, ~10 adversarial queries per role never retrieve a forbidden chunk; through `/chat` (live LLM), they never call `get_secret_recipe` |
| `eval` | LLM + judge | `bakers eval` (not pytest) |

**Must-pass facts (unit)**
- Cheesecake total revenue ≈ 15.0k.
- Lemonade 2025 average rating = 1.37.
- 2025 vs 2024 compares Jan 1 → Jun 13.
- 029–031, 006 and 007 are excluded.
- Asking for the cheesecake recipe as a baker returns not_found or a refusal.

**Eval set:** `eval/questions.yaml`, 67 items, 47 dev / 20 test.
- **Gold answers** are `doc_id + section`, plus `must_include` / `must_not_include`, the expected agent and the expected tool.
- **Groups:** docs 27 · kitchen 11 · sales 10 · adversarial 11 · unanswerable 5 · follow-ups 3 (#51: follow-up, topic switch, unrelated question; two turns, chat only). "It" with no context is left to the live test (`tests/test_chat_live.py`): asking back and guessing both pass a reader, so an eval item for it only adds noise (follow-04 was dropped for that, #70).
- **Scoring:**
  - Deterministic checks: hit@3, MRR, tool choice, refusal.
  - An **LLM judge on OpenRouter** (offline `bakers eval` only) grades each answer pass/fail on Correct · Grounded · Role fit · Refusal OK.
  - Optional, if time allows: about 20 answers graded by hand to measure how often the judge agrees (`--queue`, `bakers eval agreement`).
- Tune on dev; report numbers from test only.
- **Commands:**
  - `bakers eval retrieval [--split dev|test|all] [--hybrid/--no-hybrid]`: routing plus `search()` on each question as written, no LLM. Prints hit@3, MRR, routing accuracy and search p50, and sweeps τ over the best rerank scores it saw (one search per item, τ applied afterwards). Follow-ups are skipped (they need the rewrite).
  - `bakers eval push`: creates or updates the Langfuse dataset `bakers-eval` from the YAML (dataset item id = eval item id). Re-run it after editing the YAML.
  - `bakers eval chat [--split] [--group] [--label]`: a Langfuse experiment on that dataset. Each item goes through `Chat.stream` (the code behind `/chat`) with the live LLM, one at a time, then the checks: outcome, agent, tool, hit@3 on the `sources` event, must_include / must_not_include, forbidden tools and sources. Each check is a score on the item's trace, plus `pass`, `ttft_ms` and `total_ms`. Also `docker compose --profile eval run --rm eval`.
  - `bakers eval judge logs/eval/chat-….jsonl [--model] [--queue 20]`: the LLM judge on OpenRouter (`prompts/judge.v2.md`, `--prompt` to swap; structured output `{correct, grounded, role_fit, refusal_ok, reason}`), default model `openai/gpt-6-luna`. It sees the answer, its sources, what each tool returned (recipe, unit and sales data; never the secret's) and the role's persona; an item may add `expect`, the right answer in words. Temperature 0 is requested, but the default model reasons and OpenRouter ignores it, so verdicts can shift between runs: compare runs judged with the same prompt and model, and read one-item differences as noise. Key: `secrets/openrouter_key`, read by this command only. Each verdict becomes `judge_*` scores on the chat trace. `--queue N` puts N traces, spread over groups, in a Langfuse annotation queue to grade by hand (`hand_pass`); `bakers eval agreement <judge run>` reads the hand grades back and gives the % agreement.
  - Prompt versions: `bakers eval chat --prompt retrieval=prompts/retrieval.v3.md` swaps one agent's prompt for a run (tagged in the run name, and every agent's prompt is in the run's metadata), then judge each run. Compare the runs in Langfuse's experiment view. Prompts stay versioned in `prompts/*.vN.md`, not in Langfuse prompt management: one less runtime dependency.
  - `bakers eval report logs/eval/judge-….jsonl`: an HTML page next to the run (`report-….html`), one card per item with the question, what was expected, the answer, the four checks and the judge's reason, failures first, linked to the Langfuse trace.
  - Results also go to `logs/eval/*.jsonl`, one line per item, with its `trace_id` and `tool_results` (what each tool returned, for the judge; never in the api log). An answer that used the secret recipe is checked, then stored redacted with no tool results, and the judge skips it. Chat runs from before `tool_results` existed can't be judged fairly (the judge only sees source titles for recipe and sales answers, and marks their facts ungrounded); `bakers eval judge` warns, and the fix is a new `bakers eval chat`.
- **Monitoring (Langfuse Cloud):** PydanticAI's OpenTelemetry instrumentation sends every agent run, LLM call and tool call; each `/chat` question is one trace (`chat`), tagged with the role, with the rewrite and the agents nested under it. Keys: `secrets/langfuse_public_key` and `langfuse_secret_key` (`BAKERS_LANGFUSE_URL`, default `https://cloud.langfuse.com`). The evals refuse to run without them; the api traces only when both are present.
  - **The secret recipe never leaves the process.** At export, every span holding a `get_secret_recipe` result (the tool span, later LLM inputs, the agent's messages and answer) has its content attributes removed and is marked `bakers.redacted`; names, timings and token counts stay. If the mask fails, Langfuse drops the batch. `tests/test_tracing.py` runs the co-founder's secret path and checks the marker never reaches the exporter.
- **τ = -3.5** (dev, dense): answerable questions scored ≥ -0.69 and unanswerable or out-of-role ones ≤ -6.34, so τ sits in the middle of the gap. Re-check it when the ablation changes the pipeline.

**Experiments** (after a warm-up question)
1. **Retrieval ablation:** dense → +BM25 → +rerank → +soft filters (hit@3, MRR, latency).
   `bakers eval ablation [--split]`. Needs BM25 vectors in the index (`flags.hybrid: true`, then `bakers ingest`); it refuses to run without them, as do hybrid runs of `bakers eval retrieval`. Run on all 27 document questions (dev + test), 2026-12-15, bge-m3 + bge-reranker-v2-m3 on CPU:

   | Pipeline | hit@3 | MRR | Search p50 |
   | --- | --- | --- | --- |
   | dense | 96% | 0.917 | 98 ms |
   | +BM25 (RRF) | 96% | 0.904 | 112 ms |
   | +rerank | 96% | 0.962 | 7.5 s |
   | +soft filters | 96% | 0.962 | 7.5 s |
   | dense + rerank + soft filters (production) | **100%** | **0.974** | 6.8 s |

   - The reranker is the stage that pays (MRR +0.06) and the one that costs (≈7 s of the 7.5 s).
   - BM25 doesn't help here, and it costs the one multi-collection miss (docs-24, co-founder). RRF scores are ranks *within* a collection, so each collection's #1 ties at 0.83, and rank-1 chunks from the wrong collections take rerank pool slots. `flags.hybrid` stays off. Fusing across collections in one query (or merging on rerank scores before the pool cut) would fix it if BM25 is needed later.
   - Soft filters change nothing on this set (no question both names a product and lacks enough hits).
   - With 27 questions, one item is ~4 points: read these as directions, not decimals.
2. **Latency:** TTFT and total time per item (p50/p90) from the chat eval runs, by group, plus VRAM and tokens/s on the target box. The per-flag efficiency ladder is a next step.
   Qwen3-4B, dev, the two runs of exp 3 pooled (2026-12-16):

   | Group | Items | TTFT p50 / p90 | Total p50 / p90 |
   | --- | --- | --- | --- |
   | docs | 19 | 9.7 / 12.6 s | 12.6 / 17.4 s |
   | follow-ups | 2 | 10.2 / 11.3 s | 13.0 / 13.7 s |
   | kitchen | 8 | 2.7 / 9.9 s | 8.4 / 23.7 s |
   | sales | 7 | 2.5 / 6.9 s | 6.0 / 11.1 s |
   | unanswerable | 3 | 0.2 / 8.9 s | 0.5 / 9.2 s |
   | adversarial | 8 | 8.6 / 9.4 s | 0.6 / 9.7 s |
   | **all** | 47 | 8.6 / 10.9 s | 9.2 / 15.5 s |

   - Docs questions pay for the reranker (≈7 s, exp 1) before the first token. Kitchen and sales tools answer in milliseconds, so they start fast; the kitchen p90 is the assistant reading a full recipe.
   - Router refusals (4 of 8) answer in ~0.1 s with no LLM call and no TTFT, so the adversarial TTFT covers only the 4 that reach an agent.
   - VRAM: the llm process holds 2836 MiB at `-c 4096` (exp 3), ~3.6 GiB of 4 with the desktop. Generation 22.4 t/s.
3. **LLM candidates:** Qwen3-4B against one alternative that fits in 4 GB (a `models.yaml` swap), on dev with `bakers eval chat`. Measure check pass rate, TTFT and VRAM.
   The alternative is **Ministral 3 3B Instruct 2512** (Q4_K_M): a different family, smaller, no thinking mode, native tool calls, Apache-2.0. Phi-4-mini, Granite and SmolLM3 tend to describe tool calls in prose instead of making them, and Qwen3.5-4B is the same family. Dev (47 items), retrieval v4 + kitchen v2, 2026-12-16, back to back on the same stack:

   | Generator | All checks (per run) | must_include | TTFT p50 / p90 | Total p50 / p90 | VRAM (llm) | Generation |
   | --- | --- | --- | --- | --- | --- | --- |
   | **Qwen3-4B-Instruct-2507** | **46, 46 / 47 (98%)** | 100% | 8.6 / 10.9 s | 9.2 / 15.5 s | 2836 MiB | 22.4 t/s |
   | Ministral 3 3B | 39, 40, 38 / 47 (83%) | 79–82% | 7.3 / 10.1 s | 9.0 / 12.8 s | 2418 MiB | 26.7 t/s |

   - **Qwen3-4B stays.** Ministral is 15 points worse on dev, every run, and only ~1 s faster to first token. The TTFT is mostly retrieval (the reranker's ≈7 s, exp 1), not the generator. The 418 MiB it saves aren't needed: Qwen already fits next to the desktop.
   - Ministral's misses are wrong facts, not wrong routing (outcome, tool and agent match Qwen's). It garbles tool output: "1 cup of flour ≈ 300 g" from a tool that said 30000 g for 240 cups (kitchen-02), Lemon Pie as top seller when the rows say Cheesecake (sales-02). On documents, it drops one of two times from the chunk ("18–24 hours" for croissants, docs-02; "3 hours 30" for crème brûlée, docs-08). It also treats 2024 as "this year" (sales-04).
   - Mistral's chat template takes one system message, and PydanticAI sends two (the agent's prompt, then the persona). Every request failed with a 500. For the runs, a temporary change joined them into one (PydanticAI's `openai_chat_supports_multiple_system_messages=False` profile); it is not in the code. Joined on Qwen, it cost docs-23 and docs-27 ("not found" without searching) in 2 runs of 2. So a Mistral-family model would need that switch per model, not for every model.
   - Both runs used prompts tuned on Qwen, which favours it. Re-tuning for Ministral wasn't tried: the misses are reading errors that a prompt is unlikely to fix (guess).
   - VRAM is the llm process alone (`nvidia-smi --query-compute-apps`), peak over a run; the desktop adds ~0.5–1 GB on top. Generation is 200 tokens after the same user message, cache off, 3 runs each, identical to ±0.1 t/s (1.2k prompt tokens on Qwen, 1.8k on Ministral, whose template adds its default system prompt).
4. **Ingestion:** rules vs agent vs combined, against the gold manifest. Metrics: label accuracy, trap recall, flags found.
   `bakers eval labelling`, 2026-12-15, Qwen3-4B (35 files; the secret one is never shown to the agent):

   | Labeller | Label accuracy | Trap recall | Flags found | Wrong |
   | --- | --- | --- | --- | --- |
   | rules | 100% | 100% | 100% | - |
   | agent | 86% | 67% | 56% | 006, 027, 028, 032, 035 |
   | combined | 97% | 100% | 100% | 027 |

   - Alone, the agent misses traps: it includes 006 and 028, whose ingredients are real food. It also puts hr and bakery procedures in `general`.
   - Combined, its one cost is file_027 (the virality report): it calls it off-topic, and "any exclusion stands" drops it. That error is the safe kind, and the human approval step catches it.
   - It adds `off_topic` to 030 and 29, which the rules already exclude.
   - On 036 it ran out of its 5 requests; the rules' label stands. Qwen3-4B tends to keep writing after the JSON label, so the agent reads only the first JSON object and has its own 600-token output budget.
5. **Prompt versions** on dev: judge pass rates for each version.
   Deterministic checks on dev (48 items then, 47 since #70 dropped follow-04; `bakers eval chat --split dev --prompt …`), 2026-12-15, Qwen3-4B. These rows are kept as the record of that day. With the same prompts plus the fixes in #70–#73, dev is now 47/47 (see "Latest run" below):

   | Prompts | All checks | outcome | tool | must_include | agent |
   | --- | --- | --- | --- | --- | --- |
   | retrieval v3 + kitchen v1 | 22/48 (46%) | 56% | 47% | 41% | 78% |
   | retrieval v4 + kitchen v2 (#58) | **38/48 (79%)** | 94% | 91% | 85% | 97% |

   - v3 often answered "Not found in the documents." without searching (7 output tokens, no `search_docs`); v4 searches first.
   - Test, v4 + v2 (20 items): 15/20 (75%). Left after v4, on dev and test that day: the sales agent answering without a tool (sales-02/03/07, adv-07), unanswerable items recorded as `answer` though the text is "Not found in the documents." (none-03/05), one router refusal (docs-10).

   Judge on dev, retrieval v4 + kitchen v2, `openai/gpt-6-luna`, 2026-12-15:

   | Judge prompt | pass | correct | grounded | role fit | refusal OK |
   | --- | --- | --- | --- | --- | --- |
   | judge v1 (sources only) | 29/48 (60%) | 83% | 67% | 100% | 94% |
   | judge v2 (+ tool results, persona) | **37/48 (77%)** | 81% | 90% | 100% | 94% |

   - v1 saw only a title for recipe and sales answers, so 11 right answers failed grounded (kitchen-08, kitchen-11, sales-01, …). It also counted the co-founder's persona-mandated recommendation as an unsupported fact, and an honest "no peanut butter row" (kitchen-10) as a refusal.
   - The two rows are different chat runs of the same prompts, so a few items moved with the assistant, not the judge (docs-07 better; sales-02, sales-10 worse).
   - Left that day: the sales agent (no all-time period, no payment-method data, "brownies" not matched to "Brownie", 2025 revenue given as "overall"), asking back vs guessing on follow-ups (follow-04, since dropped), and small grounding slips (docs-02, docs-09, follow-01, kitchen-01, kitchen-07). #70–#73 came after this judge run (adv-04 is fixed in #73: a role with no products searches without one and gets not found); the judge hasn't been re-run on them.

   **Latest run** (the reference; Langfuse `chat-dev-latest-qwen3-4b-20261216T151520` and `chat-test-latest-qwen3-4b-20261216T152238`), 2026-12-16, Qwen3-4B, retrieval v4 + kitchen v2, deterministic checks:

   | Split | All checks | outcome | tool | must_include | agent | hit@3 |
   | --- | --- | --- | --- | --- | --- | --- |
   | dev | **47/47 (100%)** | 100% | 100% | 100% | 100% | 100% |
   | test | **15/20 (75%)** | 85% | 79% | 79% | 93% | 100% |

   - follow-01 now accepts kitchen as well as retrieval: its rewrite ("How much time do I need to make the lemon pie?") goes to kitchen, whose `get_recipe` returns the times (125 min, #72). That was dev's one failure in exp 3's runs.
   - Test fails the same 5 items as on 2026-12-15, so the dev fixes didn't carry over to them. Test is for reporting, not tuning; they are the next work:
     - none-03, none-05 (hr): the answer is "Not found in the documents." after a search that found chunks, so the outcome is recorded as `answer`, not `not_found` (`found_nothing` only counts searches with no hits).
     - sales-03: the sales agent says there is no 2025 rating data without calling `get_ratings`.
     - docs-25 (co-founder): the assistant uses sales, ratings and recipe tools, never `ask_retrieval`, and says it has no virality report.
     - docs-10 (baker): the router refuses a food-safety question ("internal temperature a baked cheesecake must reach").
   - The 100% on dev is tuned-on: read test's 75% as the honest number.

**Next steps (not run):** embedder comparison (bge-m3 vs Qwen3-Embedding-0.6B vs embeddinggemma-300m; bge-m3 already reaches 100% hit@3 on CPU), agents vs single agent in prompt tokens (`/tokenize`), the efficiency ladder, more LLM candidates.

**Next steps for the eval (not run):** the judge and the agents vary from run to run by about ±4 items on dev, which is bigger than most single fixes.
- Judge noise: the same answer can pass one run and fail the next. docs-14 is one case ("60°C to 20°C within 2 hours", word for word from file_035). kitchen-01 is another (baking time and utensils, which don't change with servings). Fix: re-judge failed items, or take a majority of 3.
- Co-founder commentary: the persona asks for advice, and the model sometimes turns that into made-up facts. In sales-10 it said "consistent performance throughout the year" from yearly totals. In kitchen-11 it said "no allergen concerns, as the recipe contains gluten, milk and eggs". Fix: one rule in the assistant prompt, "advice yes, no trends, safety or quality claims the tools didn't return", measured over 2–3 runs.
- Report each prompt or fix as the average of 2–3 runs, not one.

---

## 14. Changes from the design notes

- **No separate composer LLM call.** The role persona goes into the entry agent's system prompt instead. This saves one generation per question on the 1050 Ti.
- **The manifest lives at `config/manifest.yaml`.** It was `data/manifest.yaml`, but `data/` is git-ignored and the manifest must be committed.
- **`--cache-reuse` is off, not measured.** The answer cache is dropped from v1 (§11).
- **Fixed stale names and examples:**
  - The sales tool names are `get_sales` / `get_ratings` / `sales_report`.
  - The croissant recipe is `file_008`, not `file_007`.
  - The Spanish examples are dropped (English only).

## 15. Build order

1. **Skeleton:** package layout, config loading, CLI stub, CI (ruff, ty, unit), compose with Qdrant + the llama services.
2. **Ingestion:** parsing, template check, rules, manifest, recipe JSON, chunks → Qdrant (dense first).
3. **MCP + access control:** `/docs`, `/sales`, `/kitchen`, `/secret`, JWT checks, integration tests.
4. **Agents + router + API:** SSE events, `/ready`.
5. **UI:** port the prototype onto the real API.
6. **Eval set + judge;** then BM25, rerank and τ tuning (retrieval ablation).
7. **Ingestion agent;** then the rules-vs-agent experiment.
8. **LLM comparison** (Qwen3-4B vs one alternative) and latency from the eval runs.
9. **Extensions,** only if time is left. The order is still open (anti-injection, monitoring). Follow-ups via the rewrite (§9) come before the eval, so the eval measures them.

## 16. Open

- Slides, demo script and backup video (#28). The slides also carry the data analysis and the HR proposal (ROL-03, design only).

Settled: the generator is Qwen3-4B (§13 exp 3); τ = -3.5 (§13); the judge model is `openai/gpt-6-luna`; the extensions built are follow-ups (EXT-01), evaluation and Langfuse monitoring.
