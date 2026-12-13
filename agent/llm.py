"""Groq chat client. Reads the API key from the GROQ_API_KEY environment variable or the .env file."""

import os
import time
from pathlib import Path

import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_ATTEMPTS = 6
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def load_api_key(env_path: Path = PROJECT_ROOT / ".env") -> str:
    """Return the Groq key. Raises if it is missing. The key is never printed."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key and env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("GROQ_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the .env file.")
    return key


def _wait_seconds(response: requests.Response, attempt: int) -> float:
    """Use the server's Retry-After when given, otherwise back off exponentially."""
    retry_after = response.headers.get("retry-after")
    if retry_after and retry_after.replace(".", "", 1).isdigit():
        return min(float(retry_after), 120.0)
    return min(5.0 * 2**attempt, 120.0)


def chat(messages: list[dict], tools: list[dict], model: str | None = None) -> dict:
    """Send one chat request and return the assistant message. Retries rate limits and server errors."""
    headers = {
        "Authorization": f"Bearer {load_api_key()}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,
    }
    for attempt in range(MAX_ATTEMPTS):
        response = requests.post(GROQ_URL, headers=headers, json=body, timeout=120)
        if response.status_code not in RETRYABLE_STATUS:
            response.raise_for_status()
            return response.json()["choices"][0]["message"]
        if attempt == MAX_ATTEMPTS - 1:
            break
        time.sleep(_wait_seconds(response, attempt))
    response.raise_for_status()
    raise RuntimeError("unreachable")
