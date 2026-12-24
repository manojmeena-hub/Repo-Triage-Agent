# Repo Triage Agent

An MVP web application that triages public GitHub repositories or pasted git diffs/code snippets into a structured risk report: risk score (0–100), executive summary, prioritized issues, a copyable suggested patch, and a verification checklist—with automatic secret detection and redaction.

## Architecture

- **`backend/main.py`**: FastAPI server with CORS enabled, `/health`, and `POST /api/triage`.
- **`backend/github_client.py`**: Async GitHub REST API client (`httpx`) that validates repository URLs and fetches repo metadata, recursive file tree, README, recent commits, and key manifest files (`package.json`, `requirements.txt`, `pyproject.toml`, `Dockerfile`, `.env.example`), with clear error handling for invalid URLs, private/missing repos, and rate limits.
- **`backend/redactor.py`**: Regex-based secret detector and redactor for `.env` assignments, API keys (`sk-*`, `AIza*`, `AKIA*`), GitHub tokens (`ghp_*`, `github_pat_*`), Bearer tokens, and private key blocks—applied before LLM analysis and before returning results.
- **`backend/triage_agent.py`**: LLM triage engine supporting Google Gemini (`GEMINI_API_KEY`) or OpenAI-compatible APIs (`OPENAI_API_KEY`) with strict Pydantic JSON schema validation.
- **`frontend/index.html`**: Zero-build single-page UI with sample presets, loading state, risk badge, issue cards, **Copy Patch**, and **Download Markdown Report**.

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables:

```bash
cp .env.example .env
```

Edit `.env` and set at least one LLM API key:
- `GEMINI_API_KEY` (default model: `gemini-3.5-flash-lite`) **or**
- `OPENAI_API_KEY` (default model: `gpt-4o-mini`, optional `OPENAI_BASE_URL`)
- `GITHUB_TOKEN` (optional, raises GitHub REST API rate limit from 60 to 5,000 requests/hour)

## Running the App

Start the backend (one command):

```bash
uvicorn backend.main:app --reload --port 8001
```

Start the frontend static server in a second terminal (one command):

```bash
python -m http.server 5173 --directory frontend
```

Open `http://127.0.0.1:5173` in your browser. Click **Load Sample Public Repo** or **Load Sample Risky Diff**, then click **Triage Repo**.

## Running Tests

```bash
pytest
```
