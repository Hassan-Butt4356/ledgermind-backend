# Running LedgerMind

All commands run from this repository's folder (`cd LedgerMind`). The web app is a separate repository,
[ledgermind-frontend](https://github.com/Hassan-Butt4356/ledgermind-frontend); the steps below clone it next to this one.

## Option 1: Local, with your own Ollama (quickest)

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
cp .env.example .env                       # Windows: copy .env.example .env
uv sync
ollama pull qwen3:4b-instruct-2507-q8_0    # LLM_MODEL (skip if already pulled)
ollama pull qwen3-embedding:0.6b           # EMBED_MODEL (skip if already pulled)
uv run uvicorn app.main:app --reload
```

The API is now at http://localhost:8000 (docs at http://localhost:8000/docs). Start the web app in a second
terminal:

```bash
git clone https://github.com/Hassan-Butt4356/ledgermind-frontend.git ../ledgermind-frontend
cd ../ledgermind-frontend
cp .env.example .env.local                 # BACKEND_URL=http://localhost:8000
npm install
npm run dev                                # http://localhost:3000
```

Open http://localhost:3000, then:

0. **Register**: an email and a password (8+ characters). Each account sees only its own data. If the backend
   fails to start with "created before user accounts existed", move `data/ledgermind.db` aside and restart.
   Forgot the password? Use **Forgot password?** on the login page; without `SMTP_HOST` the reset link appears in
   the backend's terminal.
1. **Import**: choose `data/sample_statement.csv`, check the columns, click **Import and categorize**. For a
   7-month history, import `data/sample_history.csv` (May-Aug 2026) as well.
2. **Dashboard**: click **Run detectors**; then **Reports**, pick months and **Generate report**.

Set `JWT_SECRET` in `.env` (`python -c "import secrets; print(secrets.token_urlsafe(48))"`) so logins survive a
backend restart. If port 8000 is busy, start the API with `--port 8080` and set `BACKEND_URL` to match.

## Option 2: Docker Compose (app and Ollama in containers)

```bash
docker compose up -d --build
docker compose logs -f ollama-init         # first run only: watch the models download (~5 GB)
```

The API is at http://localhost:8000; `/health` returns 503 until the model download finishes, then 200. Run the
frontend with `npm run dev` as above, or build its Docker image (see the frontend's README).

With `DEBUG=true` in `.env`, the app container uses the Ollama already running on your machine (and the models
you pulled there), so nothing is downloaded. Use `DEBUG=false` on a server, where the bundled ollama container
pulls the models on first start.

```bash
docker compose down                        # stop (keeps models and data)
docker compose down -v                     # stop and delete the volumes (models, database, vectors)
```

## Useful commands

```bash
uv run pytest                                                   # the test suite, no Ollama needed
uv run python -m scripts.eval_categorizer                       # accuracy eval with LLM_MODEL
uv run python -m scripts.eval_categorizer --model qwen3:30b-a3b # compare another model
uv run python -m scripts.seed_vectors --reset                   # re-embed seeds after changing EMBED_MODEL
uv run python -m scripts.generate_sample_data                   # regenerate the demo CSVs and PLANTED.md
curl localhost:8000/health                                      # app, database and model status
```

API docs: http://localhost:8000/docs
