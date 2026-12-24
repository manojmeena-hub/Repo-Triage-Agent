"""Secret detection and redaction utilities for Repo Triage Agent."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_PLACEHOLDER_PREFIXES = (
    "[redacted",
    "<",
    "${",
    "process.env",
    "os.getenv",
    "os.environ",
    "env.",
)
_PLACEHOLDER_EXACT = {
    "changeme",
    "placeholder",
    "example",
    "your_api_key",
    "your-api-key",
    "your_token",
    "your-token",
    "none",
    "null",
    "true",
    "false",
    "undefined",
}

_DIRECT_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "Private key block",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "AWS Access Key ID",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "GitHub token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    (
        "API key (sk-*)",
        re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "Google API key (AIza*)",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        "[REDACTED_GOOGLE_API_KEY]",
    ),
    (
        "Slack token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
        "[REDACTED_SLACK_TOKEN]",
    ),
    (
        "Bearer token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}\b"),
        "Bearer [REDACTED_TOKEN]",
    ),
]

_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)(?<![A-Z0-9_])"
    r"(api_key|apikey|secret_key|access_token|auth_token|private_key|"
    r"db_password|database_url|github_token|openai_api_key|gemini_api_key|"
    r"password|passwd|secret|token)"
    r"(\s*[=:]\s*)(['\"]?)([^\s'\"\r\n,;]{6,})\3"
)

_ENV_FILE_PATTERN = re.compile(r"(?:^|/|\s)(\.env(?:\.(?!example|sample|template)[A-Za-z0-9_-]+)?)\b")


@dataclass
class RedactionResult:
    """Result of scanning and redacting secret-like patterns from text."""

    text: str
    findings: list[str] = field(default_factory=list)

    @property
    def had_secrets(self) -> bool:
        return len(self.findings) > 0


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in _PLACEHOLDER_EXACT:
        return True
    if any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return True
    if lowered.startswith("your_") or lowered.startswith("your-") or set(lowered) == {"x"}:
        return True
    return False


def redact_secrets(text: str) -> RedactionResult:
    """Detect and redact secret-like patterns in text, returning cleaned text and findings."""
    if not text:
        return RedactionResult(text=text, findings=[])

    cleaned = text
    findings: list[str] = []

    for label, pattern, replacement in _DIRECT_SECRET_PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            findings.append(f"{label} ({len(matches)} match{'es' if len(matches) > 1 else ''})")
            cleaned = pattern.sub(replacement, cleaned)

    assignment_hits = 0

    def _replace_assignment(match: re.Match[str]) -> str:
        nonlocal assignment_hits
        key_name, sep, quote, value = match.group(1), match.group(2), match.group(3), match.group(4)
        if _is_placeholder(value):
            return match.group(0)
        assignment_hits += 1
        return f"{key_name}{sep}{quote}[REDACTED_SECRET]{quote}"

    cleaned = _ASSIGNMENT_PATTERN.sub(_replace_assignment, cleaned)
    if assignment_hits:
        findings.append(
            f"Credential assignment ({assignment_hits} match{'es' if assignment_hits > 1 else ''})"
        )

    env_matches = _ENV_FILE_PATTERN.findall(cleaned)
    if env_matches:
        unique_envs = sorted(set(env_matches))
        findings.append(f"Committed .env file reference ({', '.join(unique_envs[:3])})")

    return RedactionResult(text=cleaned, findings=findings)


def redact_structure(data: Any) -> tuple[Any, list[str]]:
    """Recursively redact secret-like patterns in dicts/lists/strings."""
    all_findings: list[str] = []

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            res = redact_secrets(node)
            for item in res.findings:
                if item not in all_findings:
                    all_findings.append(item)
            return res.text
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        return node

    return _walk(data), all_findings
