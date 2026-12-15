# Running LedgerMind

All commands run from the project folder (`cd LedgerMind`).

## Option 1: Local, with your own Ollama (quickest)

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
cp .env.example .env                       # Windows: copy .env.example .env
uv sync
ollama pull qwen3:4b-instruct-2507-q8_0    # LLM_MODEL (skip if already pulled)
ollama pull qwen3-embedding:0.6b           # EMBED_MODEL (skip if already pulled)
uv run uvicorn app.main:app --reload
```

Open http://localhost:8000, then:

0. **Register**: the login page asks for an email and a password (8+ characters). Each account sees only its own
   data. If startup fails with "created before user accounts existed", move `data/ledgermind.db` aside and restart.
   Forgot the password? `POST /auth/password-reset/request`; without `SMTP_HOST` the reset token appears in the
   server's terminal, then `POST /auth/password-reset/confirm` with it.
1. **Upload**: choose `data/sample_statement.csv` and click **Import and categorize**. For a longer, 7-month
   history, import `data/sample_history.csv` (May-Aug 2026) as well.
2. **Dashboard**: click **Run detectors**, then **Generate report**.

If port 8000 is busy, add `--port 8080` and open http://localhost:8080 instead.

## Option 2: Docker Compose (app and Ollama in containers)

```bash
docker compose up -d --build
docker compose logs -f ollama-init         # first run only: watch the models download (~5 GB)
```

Open http://localhost:8000. `/health` returns 503 until the model download finishes, then 200.

With `DEBUG=true` in `.env`, the app container uses the Ollama already running on your machine (and the models
you pulled there), so nothing is downloaded. Use `DEBUG=false` on a server, where the bundled ollama container
pulls the models on first start.

```bash
docker compose down                        # stop (keeps models and data)
docker compose down -v                     # stop and delete the volumes (models, database, vectors)
```

## Useful commands

```bash
uv run pytest                                                   # 87 tests, no Ollama needed
uv run python -m scripts.eval_categorizer                       # accuracy eval with LLM_MODEL
uv run python -m scripts.eval_categorizer --model qwen3:30b-a3b # compare another model
uv run python -m scripts.seed_vectors --reset                   # re-embed seeds after changing EMBED_MODEL
uv run python -m scripts.generate_sample_data                   # regenerate the demo CSVs and PLANTED.md
curl localhost:8000/health                                      # app, database and model status
```

API docs: http://localhost:8000/docs
