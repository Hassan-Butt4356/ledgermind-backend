# LedgerMind

A fully local personal finance tracker. Upload a bank CSV and LedgerMind categorizes every
transaction with a local LLM plus RAG, flags unusual spending, and writes a plain-English monthly
report. No transaction data leaves the machine.

This is the backend: a FastAPI JSON API with user accounts. The web app is
[ledgermind-frontend](https://github.com/Hassan-Butt4356/ledgermind-frontend) (Next.js), which talks to this API
through its own server so the login token never reaches the browser's scripts.

**Python computes every number. The LLM only categorizes merchants and phrases verified facts.**
A number validator rejects any figure in the report that is not in the computed facts.

| Headline (own eval run, 50 held-out rows) | qwen3:4b-instruct-2507-q8_0 | qwen3:30b-a3b |
| --- | --- | --- |
| Categorization accuracy | **86%** | **90%** |
| Rows that never needed the LLM | 34% | 34% |
| Planted anomalies caught | **5 / 5**, 0 false positives | n/a (no LLM involved) |

On the demo statement (303 rows, merchants repeat across months) the cascade categorizes
**303/303 correctly** and only 24 rows (8%) reach the LLM; 254 are rule/cache hits and 25 RAG votes.

![Dashboard](docs/screenshots/dashboard.png)

## Contents

- [How it works](#how-it-works)
- [Setup](#setup) (local, Docker)
- [Configuration](#configuration)
- [API](#api)
- [Evaluation](#evaluation)
- [Anomaly detection](#anomaly-detection)
- [Insights and the number validator](#insights-and-the-number-validator)
- [Deploying to Oracle Cloud Always Free](#deploying-to-oracle-cloud-always-free)
- [Project layout](#project-layout) · [Tests](#tests) · [Limitations](#limitations-and-next-steps)

## How it works

```mermaid
flowchart TD
  UI["Browser"] -->|HTTPS| FE["Next.js frontend (ledgermind-frontend): JWT in an HttpOnly cookie"]
  FE -->|"HTTP + Authorization: Bearer JWT"| R
  subgraph APP["FastAPI app container"]
    R["Routers: /auth /imports /transactions /anomalies /insights /notifications /stats /health"]
    R --> ING["Ingest: column mapping, merchant cleanup, dedup hash"]
    R --> CAT["Categorizer: rules/cache -> kNN vote -> batched LLM -> review queue"]
    R --> AN["Anomaly detectors (pure Python)"]
    R --> INS["Facts (pandas) -> LLM narrative -> number validator"]
  end
  APP -->|read/write| DB[("SQLite (SQLModel)")]
  APP -->|retrieve/upsert| CH[("ChromaDB: labelled merchant vectors")]
  APP -->|model calls via services/llm.py| OL["Ollama: LLM_MODEL + EMBED_MODEL"]
```

**Categorization cascade.** Each import is processed per unique cleaned merchant
(`POS 4411 STARBUCKS #1234 LAHORE` -> `STARBUCKS`), cheapest check first:

1. **Rules and cache** (`source=rule`): a regex rule, or an earlier confident decision for the identical merchant.
2. **RAG vote** (`source=rag`): embed the merchant, retrieve the top 5 labelled examples from Chroma; accept when
   the top match has cosine >= `RAG_SIM_THRESHOLD` and >= `RAG_MIN_AGREE` neighbours share *its* category.
3. **LLM** (`source=llm`): batches of `LLM_BATCH_SIZE` merchants, each with its 5 neighbours as few-shot examples,
   through LlamaIndex `structured_predict` into a Pydantic model `{id, category, merchant_clean, confidence, reason}`.
   Unknown categories, missing ids, an answer echoed for the wrong merchant, or invalid JSON get **one retry**,
   then `Other` with `needs_review=true`.
4. **Review queue**: confidence < `REVIEW_CONF_THRESHOLD` sets `needs_review`. Fixing a row writes a `corrections`
   row and replaces that merchant's vectors in Chroma, so the next occurrence is caught without the LLM.

Every categorization stores the model that produced it (`LLM_MODEL` for llm, `EMBED_MODEL` for rag).

**Monthly pipeline.** Five deterministic detectors and pandas aggregates build one facts JSON. The insights model
(`LLM_MODEL_INSIGHTS`, defaulting to `LLM_MODEL`) sees only that JSON. Facts and narrative are stored together so the
dashboard shows the numbers behind every sentence.

## Setup

### Local (uv)

```bash
cp .env.example .env                       # every model name and threshold lives here
uv sync
ollama pull qwen3:4b-instruct-2507-q8_0    # LLM_MODEL
ollama pull qwen3-embedding:0.6b           # EMBED_MODEL
uv run uvicorn app.main:app --reload
```

The API runs at http://localhost:8000 (interactive docs at `/docs`). Start the
[frontend](https://github.com/Hassan-Butt4356/ledgermind-frontend) next to it (`npm install && npm run dev`, then
http://localhost:3000), create an account, import `data/sample_statement.csv` (the column mapping is detected),
then click **Run detectors** and **Generate report** on the dashboard. `GET /health` returns 503 and names any model in `.env`
that is not pulled, with the `ollama pull` command to fix it.

The labelled seed examples are embedded automatically on the first import. To re-embed (for example after changing
`EMBED_MODEL`, which switches to a new collection), run `uv run python -m scripts.seed_vectors --reset`.

### Docker Compose

```bash
docker compose up -d --build
docker compose logs -f ollama-init        # one-off: pulls LLM_MODEL and EMBED_MODEL into the ollama volume
curl localhost:8000/health                # 503 until the pull finishes, then 200
```

Compose reads `.env.example` and then `.env` if present, so a clean clone starts with the defaults. Named volumes:
`ollama_models` (models) and `app_data` (SQLite + Chroma at `/app/var`). The Ollama container publishes no host port,
so a host Ollama on 11434 keeps working.

### Command cheat sheet

The same commands are also in [RUNNING.md](RUNNING.md).

```bash
# Run locally (uses your own Ollama)
uv sync
uv run uvicorn app.main:app --reload             # add --port 8080 if 8000 is busy

# Run with Docker
docker compose up -d --build
docker compose logs -f ollama-init               # first run: model download (~5 GB)
docker compose down                              # stop (add -v to delete models and data)

# Tests, eval and maintenance
uv run pytest                                                   # 146 tests, no Ollama needed
uv run python -m scripts.eval_categorizer                       # accuracy eval with LLM_MODEL
uv run python -m scripts.eval_categorizer --model qwen3:30b-a3b # compare another model
uv run python -m scripts.seed_vectors --reset                   # re-embed seeds after changing EMBED_MODEL
uv run python -m scripts.generate_sample_data                   # regenerate the demo CSVs and PLANTED.md
curl localhost:8000/health                                      # app, database and model status
```

## Configuration

All settings are read by `app/config.py` (pydantic-settings) from the environment and `.env`. No other module
hard-codes a model name, URL or threshold.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai_compatible` (Render demo mode) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama for local runs; docker-compose sets it to the host's Ollama (`host.docker.internal`) |
| `DEBUG` | `false` | `true`: in Docker the app uses the host's Ollama and its models, and `ollama-init` pulls nothing; `false`: the bundled ollama container |
| `OLLAMA_DOCKER_URL` | empty | set by docker-compose to `http://ollama:11434`; used when `DEBUG=false` |
| `LLM_MODEL` | `qwen3:4b-instruct-2507-q8_0` | categorization model; use ...-q4_K_M on the Oracle server |
| `LLM_MODEL_INSIGHTS` | *(empty)* | optional insights model; empty = use LLM_MODEL |
| `LLM_TEMPERATURE` | `0.1` | low = stable JSON and phrasing |
| `LLM_NUM_CTX` | `8192` | context window passed to Ollama |
| `LLM_TIMEOUT_S` | `600` | per-request timeout in seconds; a report covering many months can take several minutes on CPU |
| `LLM_BATCH_SIZE` | `15` | rows per categorization prompt |
| `LLM_THINKING` | `false` | Ollama think flag; off = no reasoning trace (faster on CPU) |
| `OPENAI_COMPAT_BASE_URL` | *(empty)* | e.g. a hosted /v1 endpoint, only for openai_compatible |
| `OPENAI_COMPAT_API_KEY` | *(empty)* | secret; never commit a real value |
| `EMBED_MODEL` | `qwen3-embedding:0.6b` | or nomic-embed-text; changing it creates a new Chroma collection |
| `RAG_TOP_K` | `5` | neighbours retrieved per transaction |
| `RAG_SIM_THRESHOLD` | `0.90` | min cosine similarity of the top neighbour to accept a RAG vote |
| `RAG_MIN_AGREE` | `4` | neighbours (of RAG_TOP_K) that must agree on the category |
| `REVIEW_CONF_THRESHOLD` | `0.7` | LLM confidence below this goes to the review queue |
| `ANOMALY_Z_THRESHOLD` | `3.5` | robust z-score cut-off for amount outliers |
| `ANOMALY_MIN_HISTORY` | `10` | past transactions per category before z-scores run |
| `DUPLICATE_WINDOW_HOURS` | `48` | same merchant + amount within this window = duplicate |
| `PRICE_HIKE_PCT` | `10` | subscription increase (%) that is flagged |
| `SURGE_RATIO` | `1.5` | month total vs trailing average that counts as a surge |
| `ANOMALY_LOOKBACK_DAYS` | `90` | trailing window for z-scores and percentiles |
| `NEW_MERCHANT_PERCENTILE` | `90` | first-seen merchant above this category percentile is flagged |
| `SUBSCRIPTION_MIN_MONTHS` | `3` | months of history before a merchant counts as recurring |
| `SUBSCRIPTION_DAY_TOLERANCE` | `5` | max day-of-month drift for a recurring charge |
| `SURGE_LOOKBACK_MONTHS` | `3` | months in the trailing average for category surges |
| `SEVERITY_MEDIUM_CUTOFF` | `0.4` | severity score >= this is "medium" |
| `SEVERITY_HIGH_CUTOFF` | `0.7` | severity score >= this is "high" |
| `DATABASE_URL` | `sqlite:///./data/ledgermind.db` | any SQLAlchemy URL; Postgres works too |
| `CHROMA_DIR` | `./data/chroma` | persistent ChromaDB directory |
| `DEFAULT_CURRENCY` | `PKR` | used when the CSV has no currency column |
| `HEALTH_TIMEOUT_S` | `5` | timeout for the /health model-list call |
| `MAX_UPLOAD_MB` | `10` | largest CSV accepted by /imports (413 above it) |
| `ADMIN_EMAILS` | *(empty)* | comma-separated accounts that may open `/admin/llm` (the LLM usage page); they register like anyone else |
| `JWT_SECRET` | *(empty)* | HS256 key for login tokens, 32+ characters; secret, never commit it. Empty: a random key per process, so a restart logs everyone out (dev only) |
| `AUTH_TOKEN_DAYS` | `30` | days a login token stays valid |
| `AUTH_MIN_PASSWORD` | `8` | shortest password accepted at registration, password change and reset |
| `PASSWORD_RESET_MINUTES` | `30` | how long a reset link works |
| `PASSWORD_RESET_URL` | *(empty)* | frontend reset page; `{token}` is replaced. Empty: the email carries the bare token |
| `LOGIN_MAX_ATTEMPTS` | `5` | failed logins (or reset requests) per email in the window before 429 |
| `LOGIN_MAX_ATTEMPTS_PER_IP` | `20` | the same, per client IP |
| `LOGIN_WINDOW_MINUTES` | `15` | sliding window for both limits |
| `SMTP_HOST` | *(empty)* | mail server for reset emails; empty = write the link to the server log (dev only) |
| `SMTP_PORT` | `587` | |
| `SMTP_USER` / `SMTP_PASSWORD` | *(empty)* | secret; never commit a real value |
| `SMTP_FROM` | `LedgerMind <no-reply@localhost>` | sender address |
| `SMTP_STARTTLS` | `true` | upgrade the SMTP connection with STARTTLS |

The Chroma collection name is derived from `EMBED_MODEL` (`labelled_qwen3-embedding_0_6b`), so vectors from
different embedding models never mix. Chroma telemetry is disabled.

## Accounts

Each account sees only its own data: imports, transactions, rules it adds, corrections, anomalies, allow-list
entries and reports. The built-in rules and the labelled seed examples in Chroma are shared; a user's corrections
are stored in Chroma under their user id and only steer that user's categorization.

- Passwords are hashed with scrypt (standard library). The access token is a JWT (HS256, signed with
  `JWT_SECRET`) holding the user id, an expiry `AUTH_TOKEN_DAYS` ahead and a random id (`jti`). Only the SHA-256
  of the `jti` is stored, and every request checks it, so logging out or changing the password cancels a token
  at once even though its signature is still valid. Tokens signed with another key, with `alg: none`, or whose
  `sub` does not match the stored session are refused.
- API clients send `Authorization: Bearer <access_token>` from `/auth/register` or `/auth/login`. The Next.js
  frontend keeps it in an HttpOnly cookie on its own domain and adds the header when it forwards a request.
- Every endpoint except `/auth/*` and `/health` returns 401 without a valid token; ids belonging to another
  account return 404.
- Admins (`ADMIN_EMAILS`) also get `/admin/llm`: every model call across all accounts (task, model, status,
  latency, prompt and output tokens, tokens per second), plus categorization sources and report fact-check
  outcomes. `app/services/llm.py` records one `llm_calls` row per call; prompts and answers are never stored.
  Token counts come from the provider's response (Ollama eval counts or OpenAI `usage`); embeddings record the
  batch size instead. Calls are recorded from this version on.
- Login: after `LOGIN_MAX_ATTEMPTS` failures for one email (or `LOGIN_MAX_ATTEMPTS_PER_IP` from one address)
  within `LOGIN_WINDOW_MINUTES`, login returns 429 with `Retry-After`, even with the right password. A successful
  login clears the email's count. A wrong current password on `/auth/password` counts as a failed login, and reset
  requests have the same limits. The counters live in memory: one app process only.
- Changing the password logs out every other session. A reset link works once, for `PASSWORD_RESET_MINUTES`, and
  logs out every session. The reset request answers the same whether or not the email has an account.
- Reset emails go out over SMTP (`SMTP_*`). Set `PASSWORD_RESET_URL` to the frontend page that reads the token,
  e.g. `https://app.example.com/reset?token={token}`. Without `SMTP_HOST` the link is written to the server log,
  which is fine on your own machine and wrong on a server.
- Behind a reverse proxy, start uvicorn with `--proxy-headers --forwarded-allow-ips <proxy ip>` so the per-IP limit
  sees real client addresses.
- A database created before accounts existed is refused at startup (rows have no owner). Move it aside, restart,
  register and import the CSVs again.

```bash
curl -X POST localhost:8000/auth/register -H 'content-type: application/json' \
     -d '{"email":"me@example.com","password":"a long password"}'      # -> {"access_token": "...", ...}
curl localhost:8000/transactions -H "Authorization: Bearer $TOKEN"
```

## API

Interactive docs at http://localhost:8000/docs (use **Authorize** with the access token).

| Method | Path | Does |
| --- | --- | --- |
| POST | `/auth/register` | `{"email","password"}` -> 201 with `access_token`, expiry and the user |
| POST | `/auth/login` | Same body -> token; 401 on a wrong email or password |
| POST | `/auth/logout` | Revoke the current token (204) |
| GET | `/auth/me` | The logged-in account, with `is_admin` |
| POST | `/auth/password` | `{"current_password","new_password"}` -> 204; 400 on a wrong current password |
| POST | `/auth/password-reset/request` | `{"email"}` -> 202 always; emails a one-time link |
| POST | `/auth/password-reset/confirm` | `{"token","new_password"}` -> 204; 422 for a bad, used or expired token |
| POST | `/imports/preview` | Columns, guessed mapping and first rows of a CSV |
| POST | `/imports` | Upload CSV (+ optional `mapping` JSON); background job, returns `job_id` |
| GET | `/imports/{job_id}` | Progress and status for polling |
| GET | `/transactions` | Filter by `month`, `category`, `needs_review` |
| PATCH | `/transactions/{id}` | Change category: writes a correction and updates Chroma |
| POST | `/transactions/recategorize` | Re-run the cascade on review/uncategorized rows (job polled via `/imports/{id}`) |
| GET / POST | `/rules` | List built-in rules and your own, or add one (applies to your account only) |
| GET | `/categories` | The 15-category taxonomy |
| POST | `/anomalies/run?month=YYYY-MM` | Run all detectors for a month |
| GET | `/anomalies?month=YYYY-MM` | Flagged items, most severe first |
| PATCH | `/anomalies/{id}` | Dismiss as expected (allow-lists the merchant; for surges, the category for that month). `{"dismissed": false}` undoes it |
| GET | `/anomalies/allowlist` | Allow-list entries |
| DELETE | `/anomalies/allowlist/{id}` | Remove an entry (and un-dismiss the anomaly that created it) |
| POST | `/insights/{month}` | Build facts, generate and validate the narrative (background; `?sync=true` to wait). `{month}` may list several: `2026-10,2026-11` |
| POST | `/insights?months=2026-10&months=2026-11` | One report for the selected months together; no `months` = the latest 2 months |
| GET | `/insights/{month}` | Report + facts (same keys as above) |
| GET | `/stats/summary?month=` | Chart data |
| GET | `/health` | App, DB and model provider status |
| GET | `/notifications` | The newest 30 notifications and the unread count; a finished report or import writes one |
| POST | `/notifications/{id}/read`, `/notifications/read-all` | Mark one or all read |
| GET | `/admin/llm?days=30` | Admins only (403 otherwise): LLM calls, latency, tokens, failures and answer quality across all accounts |

Column mapping example (signed amount, day-first dates, spending shown as positive). Leave `dayfirst` out to
detect the date order from the data; an import whose dates fit both orders stops and asks.

```bash
curl -H "Authorization: Bearer $TOKEN" -F file=@statement.csv \
     -F 'mapping={"date":"Txn Date","description":"Narration","amount":"Amount","dayfirst":true,"negate_amount":true}' \
     localhost:8000/imports
```

## Evaluation

`scripts/eval_categorizer.py` runs the full cascade on the 50 held-out rows of `data/seed_labelled.csv` (30 of them
are merchants never seen in training), using an isolated Chroma store seeded with the 150 training rows and an empty
cache. It reports accuracy, a confusion matrix, the share resolved by rule / RAG / LLM, the review share and seconds
per 100 rows, and writes `data/eval/results_<model>.json`.

```bash
uv run python -m scripts.eval_categorizer                                        # LLM_MODEL
uv run python -m scripts.eval_categorizer --model qwen3:4b-instruct-2507-q4_K_M
uv run python -m scripts.eval_categorizer --model qwen3:30b-a3b
```

Results on the development laptop (CPU inference, embeddings `qwen3-embedding:0.6b`, default thresholds):

| Model | Accuracy | Known merchants | Novel merchants | Rule / RAG / LLM | Needs review | s / 100 rows |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3:4b-instruct-2507-q8_0` | 88.0% | 100% | 80.0% | 6% / 28% / 66% | 2% | 625 |
| `qwen3:4b-instruct-2507-q4_K_M` | 88.0% | 100% | 80.0% | 6% / 28% / 66% | 4% | 451 |
| `qwen3:30b-a3b` | 90.0% | 100% | 83.3% | 6% / 28% / 66% | 12% | 301 |

The two 4B rows were run back to back on 2026-12-15, so their speeds compare directly: q4_K_M is about 28%
faster here with the same accuracy, which is why it is the server model. Absolute speed depends on what else
the laptop is doing; an earlier q8_0 run on a quieter machine took 304 s per 100 rows (86.0%), close to the
30b-a3b run from the same day. With 50 rows, one row is 2 points, so 86-90% is within run-to-run noise.

Reading the numbers:

- The held-out set is deliberately hard: 60% of it is merchants the vector store has never seen, so two thirds of
  rows reach the LLM. On a real statement merchants repeat, and the share that skips the LLM is far higher
  (92% on the demo statement).
- The 4B model's errors are confident (for example `TICKETWALA` -> Travel at 0.98), so few reach the review queue.
  The 30B MoE is more accurate and better calibrated: its mistakes come with lower confidence and land in review.
- Speed is dominated by LLM output tokens on CPU; the 30B MoE (about 3B active parameters) runs at the same speed.

## Anomaly detection

All detectors are plain Python over spending rows (money out, category not Income). Thresholds come from `.env`.

| Detector | Rule |
| --- | --- |
| `amount_outlier` | Robust z-score `(x - median) / (1.4826 * MAD)` > `ANOMALY_Z_THRESHOLD` vs the category's trailing `ANOMALY_LOOKBACK_DAYS`; needs `ANOMALY_MIN_HISTORY` rows; skipped when MAD is 0, in the first month of data, and for bill categories (Rent, Utilities, Subscriptions, Fees, Education), whose merchants differ in size by design and are watched by the price-hike rule |
| `duplicate_charge` | Same merchant and amount within `DUPLICATE_WINDOW_HOURS` |
| `subscription_price_hike` | Charged about once a month in >= `SUBSCRIPTION_MIN_MONTHS` months on a similar day (`SUBSCRIPTION_DAY_TOLERANCE`), earlier amounts stable, and the new amount > `PRICE_HIKE_PCT` above last month |
| `new_merchant_large` | First-ever merchant above the category's `NEW_MERCHANT_PERCENTILE`; skipped in the first month of data |
| `category_surge` | Month total > `SURGE_RATIO` x the average of up to `SURGE_LOOKBACK_MONTHS` earlier months |

Severity = detector score (0..1) x amount weight (0.5 + 0.5 x the amount's percentile rank in the month), bucketed by
`SEVERITY_MEDIUM_CUTOFF` / `SEVERITY_HIGH_CUTOFF`. "Dismiss as expected" stores the merchant (or the surging category)
on an allow-list for that detector.

`data/sample_statement.csv` has five planted anomalies in November 2026 (listed in `data/PLANTED.md`).
`tests/test_anomalies.py` asserts that all five are detected and nothing else fires, and that September and
October are clean. With the optional `data/sample_history.csv` loaded as well, May to October stay clean apart
from one genuine outlier (a PKR 2,292 Careem ride in June, about 3x the usual fare).

## Insights and the number validator

1. `app/services/facts.py` builds one JSON object for the period (one month, or several picked on the dashboard;
   nothing picked means the latest 2 months). It names the period ("October and November 2026") so the report
   never says "this month", and for several months adds a per-month breakdown. It holds income, spending, net, savings rate, spend by category with share
   and month-over-month change, top 5 merchants, recurring charges and their total, and the month's anomalies.
2. The insights prompt (`app/prompts/insights.txt`) asks for a 2-sentence summary, 3-5 observations, the anomalies
   explained and 2 suggestions, using only numbers from the facts.
3. The validator extracts every number from the reply (thousands separators, decimals, `%`, `k` suffixes, numbers
   glued to a currency like `PKR373,553`, and number words like "three" or "doubled") and checks it against the
   numbers in the facts, rounded to the precision written. Dates ("2026-11-05", "5 November", "November 2026") are
   checked as dates, so a date's day never makes an invented count valid. It also checks attribution: a percentage
   must belong to the category or merchant it is written next to, and an amount that belongs only to other items is
   rejected. Ranking claims are checked too: calling a category "the largest" or a merchant "the top" when the
   facts rank another first is rejected. Any miss triggers one retry that names the offending numbers; a second miss stores a template report
   built from the facts (`validated=false`, `model=null`).
4. Each anomaly gets a one-sentence explanation under the same rule, falling back to the detector's rule text.

A live run on the demo data passed validation on the first attempt with `qwen3:4b-instruct-2507-q8_0`.

## Deploying to Oracle Cloud Always Free

Oracle's free Arm allowance is now 2 OCPUs and 12 GB, enough for the 4B model at q4_K_M (about 2.5 GB).

1. Create an Ubuntu 24.04 VM on the `VM.Standard.A1.Flex` shape with 2 OCPUs and 12 GB.
2. Install Docker, clone the repo, and set the smaller model:
   ```bash
   cp .env.example .env
   sed -i 's/^LLM_MODEL=.*/LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M/' .env
   docker compose up -d --build        # ollama-init pulls LLM_MODEL and EMBED_MODEL
   ```
   (`nomic-embed-text` is a lighter alternative for `EMBED_MODEL`.)
3. Open port 443 in both the VCN security list and the VM firewall. Put Caddy in front for automatic HTTPS with a
   free subdomain (DuckDNS), or use a Cloudflare Tunnel so no ports need to be open at all.
4. Add basic auth or a demo login, and load only the synthetic data. Never put real bank statements on a public demo.
5. Expect single-digit tokens per second on 2 Arm cores: imports and reports run as background jobs with progress.

For a "demo mode" on a host without Ollama (for example Render), set `LLM_PROVIDER=openai_compatible` with
`OPENAI_COMPAT_BASE_URL` / `OPENAI_COMPAT_API_KEY`; LLM and embedding calls both go through that endpoint.

## Project layout

```
app/
  main.py            FastAPI app, routers, startup checks
  config.py          pydantic-settings: every model name, URL and threshold
  db.py, models.py   SQLModel engine and tables (+ allowlist)
  schemas.py         request/response and LLM output models
  taxonomy.py        15 categories, default rules
  routers/           health, imports, transactions, anomalies, insights, stats, ui
  services/
    ingest.py        CSV parsing, column mapping, merchant cleanup, dedup hash, import job
    categorizer.py   rules/cache -> kNN vote -> batched LLM -> review queue, corrections
    vectorstore.py   LlamaIndex ChromaVectorStore, retrieval, correction upsert
    seeding.py       labelled seed examples, first-run auto-seeding
    anomalies.py     five detectors, severity, allow-list
    facts.py         monthly facts JSON
    insights.py      prompt, number validator, retry, template fallback, explanations
    llm.py           the only place that talks to Ollama / OpenAI-compatible APIs
  prompts/           categorize.txt, insights.txt, explain_anomaly.txt
data/
  sample_statement.csv   3 months of synthetic transactions with planted anomalies
  sample_history.csv     optional: 4 earlier months (May-Aug 2026), import first for a 7-month view
  seed_labelled.csv      200 labelled rows (150 train / 50 held-out test)
  PLANTED.md             the planted anomalies and why each fires
scripts/
  generate_sample_data.py  deterministic generator for the two CSVs and PLANTED.md
  seed_vectors.py          embed seeds + corrections into Chroma
  eval_categorizer.py      accuracy, confusion matrix, stage shares, speed
tests/                     pytest suite (no Ollama needed: fake embeddings and LLM)
```

## Tests

```bash
uv run pytest
```

146 tests, no Ollama required: embeddings are a deterministic character-trigram hash stored in a real Chroma
instance, and the LLM is scripted. They cover config, ingest and dedup, every cascade stage with its retries, the
correction loop, the eval metrics, all five detectors against the planted anomalies, the facts arithmetic, the
number validator, the template fallback, accounts (JWT, isolation between users, password reset, rate limits) and
the API.

## Screenshots

The [Next.js frontend](https://github.com/Hassan-Butt4356/ledgermind-frontend) on the demo data (7 months, sample
history plus sample statement).

| Dashboard | Transactions with inline edit |
| --- | --- |
| ![Dashboard](docs/screenshots/dashboard.png) | ![Transactions](docs/screenshots/transactions.png) |

| AI report (fact-checked) | Import with column mapping |
| --- | --- |
| ![AI report](docs/screenshots/reports.png) | ![Import](docs/screenshots/import.png) |

| Login | Settings |
| --- | --- |
| ![Login](docs/screenshots/login.png) | ![Settings](docs/screenshots/settings.png) |

## Limitations and next steps

- Merchant cleanup is rule-based (prefixes, tokens with digits, trailing city names); unusual bank formats may need
  more rules. Mappings are not yet saved per bank.
- Recurring charges need stable amounts or a bill category (Rent, Utilities, Subscriptions, Fees, Education), so a
  variable bill filed under another category is missed.
- The attribution check is a heuristic (nearest named category or merchant in the sentence); it can be fooled by
  unusual phrasing, and the retry or template fallback is the safety net.
- Dismissing only allow-lists; it does not tune thresholds yet. The optional IsolationForest detector, basic auth
  and a Caddy config for a public demo, and UI screens for rules and the allow-list are not built (API only).
- The schema upgrade only adds new nullable columns; there are no full migrations.
- Stretch goals from the spec: "ask your money" chat (`NLSQLTableQueryEngine`), PDF import via OCR models, budgets,
  scheduled reports, multi-currency.
