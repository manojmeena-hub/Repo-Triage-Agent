# Repo Triage Agent

An AI-powered GitHub repository triage assistant built with the **Gemini API**. It helps maintainers classify incoming issues, summarize pull requests, and prioritize work faster by turning raw repository activity into structured, actionable insights.

## Features
- **Issue Classification & Triage:** Categorizes incoming GitHub issues by intent, priority, and likely area to speed up routing.
- **PR & Diff Summarization:** Generates concise summaries and key context to reduce manual code review overhead.
- **Human-in-the-Loop Workflow:** Keeps maintainers in control of final labels, assignments, and merge decisions.
- **Automated Testing:** Includes unit tests (under `tests/`) to verify triage logic.

## Tech Stack
- **AI / LLM:** Gemini API
- **Language:** Python

## Project Structure
```text
Repo-Triage-Agent/
├── tests/
│   └── test_triage.py
├── requirements.txt
├── .env.example
└── README.md
