"""LLM-powered repository and diff triage agent with strict structured JSON output."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from backend.redactor import redact_secrets, redact_structure

RiskLevel = Literal["Low", "Medium", "High"]
IssueSeverity = Literal["Low", "Medium", "High", "Critical"]


class TriageIssue(BaseModel):
    severity: IssueSeverity
    category: str = Field(
        ...,
        description="Category such as secret/env leak, missing tests, broken setup/dependencies, security, or code quality",
    )
    file_or_area: str = Field(..., description="Affected file path or repository area")
    explanation: str = Field(..., description="Concise explanation of the issue and its impact")


class TriageReport(BaseModel):
    risk_score: int = Field(..., ge=0, le=100)
    risk_level: RiskLevel
    executive_summary: str = Field(..., min_length=10)
    top_issues: list[TriageIssue] = Field(default_factory=list)
    suggested_patch: str = Field(
        ...,
        description="Copyable unified diff or concrete fix commands",
    )
    next_checks: list[str] = Field(default_factory=list)


class TriageAgentError(Exception):
    """Raised when LLM configuration or inference fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


SYSTEM_PROMPT = """You are Repo Triage Agent, a senior security & DevOps engineer triaging a GitHub repository or git diff/code snippet.
Analyze the provided input and return ONLY a valid JSON object matching this exact schema:
{
  "risk_score": <integer 0-100>,
  "risk_level": <"Low" | "Medium" | "High">,
  "executive_summary": "<3-4 concise lines summarizing overall health, key risks, and readiness>",
  "top_issues": [
    {
      "severity": <"Low" | "Medium" | "High" | "Critical">,
      "category": "<e.g. secret/env leak | missing tests | broken setup/dependencies | security | code quality | documentation>",
      "file_or_area": "<specific file path or repo area>",
      "explanation": "<clear, actionable explanation>"
    }
  ],
  "suggested_patch": "<a copyable unified diff (--- a/... +++ b/...) or concrete shell/fix commands addressing the highest-priority issue>",
  "next_checks": [
    "<short verification step 1>",
    "<short verification step 2>",
    "<short verification step 3>"
  ]
}

Rules:
- Be concrete and ground findings in the actual files, commits, README, or diff provided.
- Never invent file paths that were not in the input.
- If secrets were redacted (marked [REDACTED_*]), flag a "secret/env leak" issue without repeating any raw secret.
- Keep top_issues between 2 and 6 items, ordered from highest to lowest severity.
- Keep next_checks to 3-5 concise, actionable verification steps.
- Output strictly JSON with no markdown fences or extra commentary."""


def get_active_llm_provider() -> str | None:
    """Return the configured LLM provider name ('gemini' or 'openai'), or None."""
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return None


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _parse_json_lenient(raw: str, provider_label: str) -> dict[str, Any]:
    """Parse LLM JSON output, repairing stray unescaped backslashes or control chars."""
    cleaned = _strip_json_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        sanitized = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", cleaned)
        try:
            return json.loads(sanitized, strict=False)
        except json.JSONDecodeError as exc:
            raise TriageAgentError(
                f"{provider_label} returned invalid JSON: {exc}", status_code=502
            ) from exc


async def _call_gemini(prompt_text: str, api_key: str) -> dict[str, Any]:
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        try:
            resp = await client.post(endpoint, params={"key": api_key}, json=payload)
        except httpx.RequestError as exc:
            raise TriageAgentError(f"Failed to reach Gemini API: {exc}", status_code=502) from exc

    if resp.status_code != 200:
        detail = resp.text[:300]
        raise TriageAgentError(
            f"Gemini API error ({resp.status_code}): {detail}", status_code=502
        )

    data = resp.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise TriageAgentError(
            "Gemini API returned an unexpected response structure.", status_code=502
        ) from exc

    return _parse_json_lenient(text, "Gemini API")


async def _call_openai(prompt_text: str, api_key: str) -> dict[str, Any]:
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    endpoint = f"{base_url}/chat/completions"

    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        try:
            resp = await client.post(endpoint, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise TriageAgentError(f"Failed to reach OpenAI API: {exc}", status_code=502) from exc

    if resp.status_code != 200:
        detail = resp.text[:300]
        raise TriageAgentError(
            f"OpenAI API error ({resp.status_code}): {detail}", status_code=502
        )

    data = resp.json()
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise TriageAgentError(
            "OpenAI API returned an unexpected response structure.", status_code=502
        ) from exc

    try:
        return json.loads(_strip_json_fences(text))
    except json.JSONDecodeError as exc:
        raise TriageAgentError(
            f"OpenAI API returned invalid JSON: {exc}", status_code=502
        ) from exc


def _normalize_report_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor LLM formatting variations before Pydantic validation."""
    score = raw.get("risk_score", 50)
    try:
        score_int = max(0, min(100, int(round(float(score)))))
    except (TypeError, ValueError):
        score_int = 50
    raw["risk_score"] = score_int

    level = str(raw.get("risk_level", "")).strip().capitalize()
    if level not in {"Low", "Medium", "High"}:
        level = "Low" if score_int <= 33 else ("Medium" if score_int <= 66 else "High")
    raw["risk_level"] = level

    if isinstance(raw.get("executive_summary"), list):
        raw["executive_summary"] = "\n".join(str(x) for x in raw["executive_summary"])

    return raw


async def analyze_with_llm(raw_input: str) -> tuple[TriageReport, list[str]]:
    """Redact secrets from input, run LLM triage, redact output, and validate schema."""
    provider = get_active_llm_provider()
    if not provider:
        raise TriageAgentError(
            "No LLM API key is configured. Set GEMINI_API_KEY or OPENAI_API_KEY in your .env file.",
            status_code=503,
        )

    input_redaction = redact_secrets(raw_input)
    prompt_text = input_redaction.text
    if input_redaction.had_secrets:
        prompt_text = (
            "[SECURITY NOTICE: Secret-like patterns were detected and redacted in the input: "
            + ", ".join(input_redaction.findings)
            + "]\n\n"
            + prompt_text
        )

    if provider == "gemini":
        raw_json = await _call_gemini(prompt_text, os.getenv("GEMINI_API_KEY", "").strip())
    else:
        raw_json = await _call_openai(prompt_text, os.getenv("OPENAI_API_KEY", "").strip())

    cleaned_json, output_findings = redact_structure(_normalize_report_dict(raw_json))

    try:
        report = TriageReport.model_validate(cleaned_json)
    except ValidationError as exc:
        raise TriageAgentError(
            f"LLM output did not match required triage schema: {exc.errors()}",
            status_code=502,
        ) from exc

    combined_findings = list(dict.fromkeys([*input_redaction.findings, *output_findings]))
    return report, combined_findings
