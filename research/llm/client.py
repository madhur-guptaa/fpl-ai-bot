"""
Any OpenAI-compatible chat API: a hosted model, or a local server on the Mac or the GPU machine.

Settings come from the environment or a git-ignored research/.env:
  LLM_BASE_URL    e.g. http://127.0.0.1:8080/v1
  LLM_MODEL       the model name the server expects
  LLM_API_KEY     not needed for local servers
  LLM_EXTRA_BODY  JSON merged into each request, e.g. {"chat_template_kwargs": {"enable_thinking": false}}.
                  null removes a field the API rejects: {"logprobs": null, "top_logprobs": null}
"""
import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
RETRY_CODES = (408, 429, 500, 502, 503, 504)
MAX_WAIT = 60  # seconds between tries, unless the API asks for longer
MAX_RETRY_AFTER = 300


def _settings() -> Dict[str, str]:
    values = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            key, found, value = line.partition("=")
            if found and not line.lstrip().startswith("#"):
                values[key.strip()] = value.strip().strip("'\"")
    return {**values, **{k: v for k, v in os.environ.items() if k.startswith("LLM_")}}


@dataclass
class Reply:
    text: str
    choice: Optional[str]  # the letter picked
    probabilities: Dict[str, float]  # over the letters, when the API gives token probabilities
    tokens_in: int
    tokens_out: int


class ChatClient:
    def __init__(self, base_url=None, model=None, timeout=300, retries=8):
        s = _settings()
        self.url = (base_url or s["LLM_BASE_URL"]).rstrip("/") + "/chat/completions"
        self.model = model or s["LLM_MODEL"]
        self.key, self.extra = s.get("LLM_API_KEY", ""), json.loads(s.get("LLM_EXTRA_BODY", "{}"))
        self.timeout, self.retries = timeout, retries

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        for attempt in range(self.retries + 1):
            wait = min(MAX_WAIT, 2 ** attempt)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                answer = json.loads(raw)
                if isinstance(answer, dict) and answer.get("choices"):
                    return answer
                problem = f"reply without choices: {raw[:300]!r}"
            except urllib.error.HTTPError as e:
                problem = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code not in RETRY_CODES:
                    raise RuntimeError(f"Model API: {problem}") from None
                asked = e.headers.get("Retry-After", "") if e.headers else ""
                wait = max(wait, min(MAX_RETRY_AFTER, int(asked))) if asked.isdigit() else wait
            # Timeouts, dropped connections and cut-off replies. URLError is an OSError, JSON errors are ValueErrors.
            except (OSError, http.client.HTTPException, ValueError) as e:
                problem = repr(e)
            if attempt < self.retries:
                time.sleep(wait)
        raise RuntimeError(f"Model API failed {self.retries + 1} times: {problem}")

    def settings(self, reasoning: bool) -> dict:
        """Everything in the request except the messages."""
        body = {"model": self.model, "temperature": 0, "max_tokens": 400 if reasoning else 4}
        if not reasoning:
            body.update(logprobs=True, top_logprobs=11)
        return {k: v for k, v in {**body, **self.extra}.items() if v is not None}

    def choose(self, messages, letters: Iterable[str], reasoning: bool) -> Reply:
        answer = self._post({**self.settings(reasoning), "messages": messages})
        choice, usage = answer["choices"][0], answer.get("usage") or {}
        text = choice["message"].get("content") or ""
        first = ((choice.get("logprobs") or {}).get("content") or [{}])[0]
        probabilities = {} if reasoning else letter_probabilities(first.get("top_logprobs") or [], letters)
        return Reply(text, read_letter(text, letters, reasoning), probabilities,
                     usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def letter_probabilities(top: Iterable[dict], letters: Iterable[str]) -> Dict[str, float]:
    found = {letter: 0.0 for letter in letters}
    for entry in top:
        token = entry.get("token", "").strip().strip(".")
        if token in found:
            found[token] += math.exp(entry["logprob"])
    total = sum(found.values())
    return {k: v / total for k, v in found.items()} if total else {}


def read_letter(text: str, letters: Iterable[str], reasoning: bool) -> Optional[str]:
    """
    The letter answered, or None. "A" and "I" are also words, so only a capital that ends the line or is
    followed by punctuation counts: 'B' and '**B.** because', but not 'I would choose B'.
    """
    letter = rf"(?i:option)?\W*([{''.join(letters)}])(?=\s*(?:[.,:;)*_]|\n|$))"
    if reasoning:
        found = re.findall(rf"(?i:\banswer\b)\W*(?:(?i:is)\b\W*)?{letter}", text)
        return found[-1] if found else None
    match = re.match(rf"\W*{letter}", text)
    return match[1] if match else None
