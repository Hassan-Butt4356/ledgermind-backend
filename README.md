# LedgerMind

A fully local personal finance tracker: import a bank CSV, get every transaction categorized by a local LLM with
RAG, see unusual payments flagged, and read a monthly report whose numbers are checked against your own data.

| Part | Folder | Stack |
| --- | --- | --- |
| API | [`ledgermind-backend/`](ledgermind-backend) | FastAPI, SQLModel + SQLite, LlamaIndex, ChromaDB, Ollama, JWT accounts |
| Web app | [ledgermind-frontend](https://github.com/Hassan-Butt4356/ledgermind-frontend) (separate repo, cloned next to the backend) | Next.js 16, Tailwind CSS 4 |

![Dashboard](ledgermind-backend/docs/screenshots/dashboard.png)

## Run both

```bash
git clone https://github.com/Hassan-Butt4356/LedgerMind.git
cd LedgerMind
git clone https://github.com/Hassan-Butt4356/ledgermind-frontend.git

# terminal 1: the API (needs Ollama with the models in .env)
cd ledgermind-backend
cp .env.example .env
uv sync
uv run uvicorn app.main:app --reload            # http://localhost:8000/docs

# terminal 2: the web app
cd ledgermind-frontend
cp .env.example .env.local
npm install
npm run dev                                      # http://localhost:3000
```

Details: [backend README](ledgermind-backend/README.md), [backend RUNNING.md](ledgermind-backend/RUNNING.md),
[frontend README](https://github.com/Hassan-Butt4356/ledgermind-frontend#readme).
