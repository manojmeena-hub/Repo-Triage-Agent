"""GitHub REST API client for fetching public repository context."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx


class GitHubClientError(Exception):
    """Raised when GitHub URL validation or API fetching fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class CommitSummary:
    sha: str
    message: str
    author: str
    date: str


@dataclass
class RepoContext:
    owner: str
    repo: str
    url: str
    description: str
    default_branch: str
    language: str
    stars: int
    open_issues: int
    license_name: str
    file_tree: list[str] = field(default_factory=list)
    tree_truncated: bool = False
    readme: str = ""
    recent_commits: list[CommitSummary] = field(default_factory=list)
    key_files: dict[str, str] = field(default_factory=dict)

    def to_prompt_text(self) -> str:
        """Format repository context into a concise prompt payload for the LLM."""
        tree_lines = "\n".join(f"- {p}" for p in self.file_tree[:200])
        if self.tree_truncated or len(self.file_tree) > 200:
            tree_lines += f"\n... (showing {min(len(self.file_tree), 200)} of {len(self.file_tree)}+ files)"

        commit_lines = "\n".join(
            f"- {c.sha} ({c.date}) {c.author}: {c.message}" for c in self.recent_commits
        ) or "- No recent commits found"

        key_files_section = ""
        if self.key_files:
            parts = []
            for path, content in self.key_files.items():
                parts.append(f"### {path}\n```\n{content}\n```")
            key_files_section = "\n\n## Key Configuration / Manifest Files\n" + "\n\n".join(parts)

        return (
            f"# GitHub Repository: {self.owner}/{self.repo}\n"
            f"URL: {self.url}\n"
            f"Description: {self.description or 'N/A'}\n"
            f"Default Branch: {self.default_branch}\n"
            f"Primary Language: {self.language or 'Unknown'}\n"
            f"Stars: {self.stars} | Open Issues: {self.open_issues} | License: {self.license_name or 'None'}\n\n"
            f"## File Tree\n{tree_lines or '(empty)'}\n\n"
            f"## Recent Commits\n{commit_lines}\n\n"
            f"## README\n{self.readme or '(No README found)'}"
            f"{key_files_section}"
        )


def parse_github_url(url: str) -> tuple[str, str]:
    """Extract (owner, repo) from a GitHub repository URL."""
    raw = url.strip()
    if not raw:
        raise GitHubClientError("Repository URL cannot be empty.", status_code=400)

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise GitHubClientError(
            "Invalid GitHub URL. Use a full URL like https://github.com/owner/repo.",
            status_code=400,
        )

    host = parsed.netloc.lower()
    if host not in {"github.com", "www.github.com"}:
        raise GitHubClientError(
            f"Unsupported host '{parsed.netloc}'. Please provide a github.com repository URL.",
            status_code=400,
        )

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        raise GitHubClientError(
            "Invalid GitHub repository path. Expected format: https://github.com/owner/repo.",
            status_code=400,
        )

    owner = parts[0]
    repo = parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo:
        raise GitHubClientError(
            "Invalid GitHub repository URL. Could not determine owner and repository name.",
            status_code=400,
        )

    return owner, repo


def _handle_github_error(response: httpx.Response, owner: str, repo: str) -> None:
    """Translate GitHub HTTP error responses into clear user-facing messages."""
    status = response.status_code
    if status == 404:
        raise GitHubClientError(
            f"Repository '{owner}/{repo}' was not found or is private. "
            "Only public repositories are supported without a GITHUB_TOKEN.",
            status_code=404,
        )
    if status == 401:
        raise GitHubClientError(
            "GitHub API authentication failed (401). Please verify your GITHUB_TOKEN.",
            status_code=401,
        )
    if status in (403, 429):
        remaining = response.headers.get("X-RateLimit-Remaining")
        reset_ts = response.headers.get("X-RateLimit-Reset")
        if remaining == "0" or status == 429:
            reset_note = ""
            if reset_ts and reset_ts.isdigit():
                reset_dt = datetime.fromtimestamp(int(reset_ts), tz=timezone.utc)
                reset_note = f" Rate limit resets at {reset_dt.strftime('%H:%M:%S UTC')}."
            raise GitHubClientError(
                f"GitHub API rate limit exceeded.{reset_note} "
                "Set GITHUB_TOKEN in your .env file to raise the limit from 60 to 5,000 requests/hour.",
                status_code=429,
            )
        raise GitHubClientError(
            f"Access forbidden to '{owner}/{repo}' (403). It may be private or restricted.",
            status_code=403,
        )
    if status >= 400:
        raise GitHubClientError(
            f"GitHub API returned unexpected error ({status}) for '{owner}/{repo}'.",
            status_code=502,
        )


async def fetch_repo_context(url: str, token: str | None = None) -> RepoContext:
    """Fetch public repository metadata, file tree, README, commits, and key manifests."""
    owner, repo = parse_github_url(url)
    gh_token = token if token is not None else os.getenv("GITHUB_TOKEN", "").strip()

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "Repo-Triage-Agent/1.0",
    }
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    base_api = f"https://api.github.com/repos/{owner}/{repo}"

    async with httpx.AsyncClient(timeout=15.0, headers=headers, follow_redirects=True) as client:
        try:
            repo_resp = await client.get(base_api)
        except httpx.RequestError as exc:
            raise GitHubClientError(
                f"Network error while contacting GitHub API: {exc}",
                status_code=502,
            ) from exc

        if repo_resp.status_code != 200:
            _handle_github_error(repo_resp, owner, repo)

        meta = repo_resp.json()
        if meta.get("private"):
            raise GitHubClientError(
                f"Repository '{owner}/{repo}' is private. Only public repositories are supported.",
                status_code=403,
            )

        default_branch = meta.get("default_branch") or "main"
        license_info = meta.get("license") or {}

        # Fetch recursive file tree
        file_tree: list[str] = []
        tree_truncated = False
        try:
            tree_resp = await client.get(
                f"{base_api}/git/trees/{default_branch}", params={"recursive": "1"}
            )
            if tree_resp.status_code == 200:
                tree_data = tree_resp.json()
                tree_truncated = bool(tree_data.get("truncated", False))
                file_tree = [
                    item["path"]
                    for item in tree_data.get("tree", [])
                    if item.get("type") == "blob" and item.get("path")
                ]
        except httpx.RequestError:
            pass

        # Fetch README
        readme_text = ""
        try:
            readme_resp = await client.get(
                f"{base_api}/readme",
                headers={**headers, "Accept": "application/vnd.github.raw+json"},
            )
            if readme_resp.status_code == 200:
                readme_text = readme_resp.text[:6000]
        except httpx.RequestError:
            pass

        # Fetch recent commits
        recent_commits: list[CommitSummary] = []
        try:
            commits_resp = await client.get(f"{base_api}/commits", params={"per_page": "8"})
            if commits_resp.status_code == 200:
                for item in commits_resp.json():
                    commit_obj = item.get("commit") or {}
                    author_obj = commit_obj.get("author") or {}
                    msg = (commit_obj.get("message") or "").splitlines()[0][:120]
                    recent_commits.append(
                        CommitSummary(
                            sha=(item.get("sha") or "")[:7],
                            message=msg,
                            author=author_obj.get("name") or "unknown",
                            date=(author_obj.get("date") or "")[:10],
                        )
                    )
        except httpx.RequestError:
            pass

        # Fetch up to 3 key manifest/setup files if present in the tree
        candidate_manifests = [
            "package.json",
            "requirements.txt",
            "pyproject.toml",
            "Dockerfile",
            ".env.example",
        ]
        key_files: dict[str, str] = {}
        tree_set = set(file_tree)
        for path in candidate_manifests:
            if path in tree_set and len(key_files) < 3:
                try:
                    raw_resp = await client.get(
                        f"{base_api}/contents/{path}",
                        headers={**headers, "Accept": "application/vnd.github.raw+json"},
                    )
                    if raw_resp.status_code == 200:
                        key_files[path] = raw_resp.text[:2000]
                except httpx.RequestError:
                    pass

        return RepoContext(
            owner=owner,
            repo=repo,
            url=meta.get("html_url") or f"https://github.com/{owner}/{repo}",
            description=meta.get("description") or "",
            default_branch=default_branch,
            language=meta.get("language") or "",
            stars=int(meta.get("stargazers_count") or 0),
            open_issues=int(meta.get("open_issues_count") or 0),
            license_name=license_info.get("spdx_id") or license_info.get("name") or "",
            file_tree=file_tree,
            tree_truncated=tree_truncated,
            readme=readme_text,
            recent_commits=recent_commits,
            key_files=key_files,
        )
