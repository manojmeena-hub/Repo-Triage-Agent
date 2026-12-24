"""Unit and API tests for Repo Triage Agent."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.github_client import GitHubClientError, _handle_github_error, parse_github_url
from backend.main import app
from backend.redactor import redact_secrets, redact_structure
from backend.triage_agent import _parse_json_lenient

client = TestClient(app)


def test_parse_github_url_valid() -> None:
    assert parse_github_url("https://github.com/pallets/flask") == ("pallets", "flask")
    assert parse_github_url("https://github.com/pallets/flask.git") == ("pallets", "flask")
    assert parse_github_url("https://github.com/pallets/flask/tree/main") == ("pallets", "flask")


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not-a-url",
        "https://gitlab.com/owner/repo",
        "https://github.com/only-owner",
    ],
)
def test_parse_github_url_invalid(bad_url: str) -> None:
    with pytest.raises(GitHubClientError):
        parse_github_url(bad_url)


def test_handle_github_error_404_and_rate_limit() -> None:
    resp_404 = httpx.Response(404)
    with pytest.raises(GitHubClientError) as exc_404:
        _handle_github_error(resp_404, "owner", "private-repo")
    assert exc_404.value.status_code == 404
    assert "private" in exc_404.value.message.lower()

    resp_403 = httpx.Response(
        403,
        headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1735689600"},
    )
    with pytest.raises(GitHubClientError) as exc_403:
        _handle_github_error(resp_403, "owner", "repo")
    assert exc_403.value.status_code == 429
    assert "rate limit" in exc_403.value.message.lower()


def test_redact_secrets_and_preserve_placeholders() -> None:
    sample = (
        'OPENAI_API_KEY="sk-proj-abc1234567890xyz987654321"\n'
        "GOOGLE_KEY=AIzaSyDummyKey1234567890123456789012345\n"
        'SAFE_KEY = os.getenv("OPENAI_API_KEY")\n'
        "EXAMPLE_KEY = <your-token>\n"
    )
    res = redact_secrets(sample)
    assert res.had_secrets is True
    assert "sk-proj-abc1234567890xyz987654321" not in res.text
    assert "AIzaSyDummyKey1234567890123456789012345" not in res.text
    assert "[REDACTED_API_KEY]" in res.text
    assert "[REDACTED_GOOGLE_API_KEY]" in res.text
    assert 'os.getenv("OPENAI_API_KEY")' in res.text
    assert "<your-token>" in res.text


def test_redact_structure() -> None:
    payload = {
        "executive_summary": "Leaked ghp_123456789012345678901234567890123456 in config.",
        "top_issues": [{"explanation": "Remove AKIA1234567890ABCDEF"}],
    }
    cleaned, findings = redact_structure(payload)
    assert "ghp_" not in cleaned["executive_summary"]
    assert "AKIA1234567890ABCDEF" not in cleaned["top_issues"][0]["explanation"]
    assert len(findings) >= 2


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "llm_provider" in body
    assert "github_token_configured" in body


def test_triage_requires_input() -> None:
    resp = client.post("/api/triage", json={})
    assert resp.status_code == 400


def test_triage_diff_end_to_end_with_mocked_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key")
    mock_llm_output = {
        "risk_score": 82,
        "risk_level": "High",
        "executive_summary": "Hardcoded API key detected in configuration.\nImmediate rotation and env migration required.",
        "top_issues": [
            {
                "severity": "Critical",
                "category": "secret/env leak",
                "file_or_area": "app/config.py",
                "explanation": "API key was committed directly in source code.",
            }
        ],
        "suggested_patch": "--- a/app/config.py\n+++ b/app/config.py\n-API_KEY='...'\n+API_KEY=os.getenv('API_KEY')",
        "next_checks": [
            "Rotate the exposed API key",
            "Verify .env is in .gitignore",
            "Run pytest",
        ],
    }

    with patch("backend.triage_agent._call_gemini", new=AsyncMock(return_value=mock_llm_output)):
        resp = client.post(
            "/api/triage",
            json={
                "diff_or_snippet": 'API_KEY = "sk-proj-secret1234567890abcdefghijklmnop"'
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["source_type"] == "diff_snippet"
    assert data["secrets_redacted"] is True
    assert data["triage"]["risk_score"] == 82
    assert data["triage"]["risk_level"] == "High"
    assert len(data["triage"]["top_issues"]) == 1


def test_parse_json_lenient_repairs_invalid_escapes() -> None:
    raw = '{"suggested_patch": "run .\\.venv\\Scripts\\python.exe -m pytest", "risk_score": 25}'
    parsed = _parse_json_lenient(raw, "Gemini API")
    assert parsed["risk_score"] == 25
    assert "python.exe" in parsed["suggested_patch"]
