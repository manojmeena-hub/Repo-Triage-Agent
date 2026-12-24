"""FastAPI entrypoint for Repo Triage Agent."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.github_client import GitHubClientError, RepoContext, fetch_repo_context
from backend.triage_agent import (
    TriageAgentError,
    TriageReport,
    analyze_with_llm,
    get_active_llm_provider,
)

load_dotenv()

app = FastAPI(
    title="Repo Triage Agent API",
    version="1.0.0",
    description="Triage public GitHub repositories and git diffs with structured risk analysis.",
)

raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
allowed_origins = (
    ["*"]
    if raw_origins == "*"
    else [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TriageRequest(BaseModel):
    repo_url: str | None = Field(default=None, description="Public GitHub repository URL")
    diff_or_snippet: str | None = Field(
        default=None, description="Pasted git diff or code snippet"
    )


class RepoMetadataOut(BaseModel):
    owner: str
    repo: str
    url: str
    description: str
    default_branch: str
    language: str
    stars: int
    open_issues: int
    license_name: str
    file_count: int
    recent_commits_count: int


class TriageResponse(BaseModel):
    source_type: str
    repo_metadata: RepoMetadataOut | None = None
    secrets_redacted: bool
    redacted_secrets: list[str] = Field(default_factory=list)
    triage: TriageReport


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Return service health and configuration status (no secrets exposed)."""
    return {
        "status": "ok",
        "llm_provider": get_active_llm_provider() or "unconfigured",
        "github_token_configured": bool(os.getenv("GITHUB_TOKEN", "").strip()),
    }


@app.post("/api/triage", response_model=TriageResponse)
async def triage_repository(request: TriageRequest) -> TriageResponse:
    """Fetch repo context (if URL given) and/or analyze diff/snippet via LLM."""
    repo_url = (request.repo_url or "").strip()
    snippet = (request.diff_or_snippet or "").strip()

    if not repo_url and not snippet:
        raise HTTPException(
            status_code=400,
            detail="Provide either a public GitHub repository URL or a pasted git diff / code snippet.",
        )

    repo_ctx: RepoContext | None = None
    prompt_sections: list[str] = []

    if repo_url:
        try:
            repo_ctx = await fetch_repo_context(repo_url)
        except GitHubClientError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        prompt_sections.append(repo_ctx.to_prompt_text())

    if snippet:
        truncated_snippet = snippet[:12000]
        prompt_sections.append(f"# Pasted Git Diff / Code Snippet\n```\n{truncated_snippet}\n```")

    combined_input = "\n\n---\n\n".join(prompt_sections)

    try:
        report, secret_findings = await analyze_with_llm(combined_input)
    except TriageAgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    source_type = (
        "combined"
        if (repo_url and snippet)
        else ("github_repo" if repo_url else "diff_snippet")
    )

    repo_meta_out = None
    if repo_ctx is not None:
        repo_meta_out = RepoMetadataOut(
            owner=repo_ctx.owner,
            repo=repo_ctx.repo,
            url=repo_ctx.url,
            description=repo_ctx.description,
            default_branch=repo_ctx.default_branch,
            language=repo_ctx.language,
            stars=repo_ctx.stars,
            open_issues=repo_ctx.open_issues,
            license_name=repo_ctx.license_name,
            file_count=len(repo_ctx.file_tree),
            recent_commits_count=len(repo_ctx.recent_commits),
        )

    return TriageResponse(
        source_type=source_type,
        repo_metadata=repo_meta_out,
        secrets_redacted=len(secret_findings) > 0,
        redacted_secrets=secret_findings,
        triage=report,
    )
