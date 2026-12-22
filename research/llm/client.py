"""
Any OpenAI-compatible chat API: a hosted model, or a local server on the Mac or the GPU machine.

Settings come from the environment or a git-ignored research/.env:
  LLM_BASE_URL    e.g. http://127.0.0.1:8080/v1
  LLM_MODEL       the model name the server expects
  LLM_API_KEY     not needed for local servers
  LLM_EXTRA_BODY  extra JSON for the request, e.g. {"chat_template_kwargs": {"enable_thinking": false}}
"""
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
RETRY_CODES = (429, 500, 502, 503, 504)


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
    def __init__(self, base_url=None, model=None, timeout=300, retries=5):
        s = _settings()
        self.url = (base_url or s["LLM_BASE_URL"]).rstrip("/") + "/chat/completions"
        self.model = model or s["LLM_MODEL"]
        self.key, self.extra = s.get("LLM_API_KEY", ""), json.loads(s.get("LLM_EXTRA_BODY", "{}"))
        self.timeout, self.retries = timeout, retries

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_CODES or attempt == self.retries:
                    raise RuntimeError(f"HTTP {e.code} from the model API: {e.read()[:300]!r}") from None
            except urllib.error.URLError:
                if attempt == self.retries:
                    raise
            time.sleep(min(60, 2 ** attempt))
        raise AssertionError("unreachable")

    def choose(self, messages, letters: Iterable[str], reasoning: bool) -> Reply:
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 400 if reasoning else 4, **self.extra}
        if not reasoning:
            body.update(logprobs=True, top_logprobs=11)
        answer = self._post(body)
        choice, usage = answer["choices"][0], answer.get("usage", {})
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
    allowed = "".join(letters)
    if reasoning:
        found = re.findall(rf"answer\W*(?:is\W*)?(?:option\W*)?([{allowed}])\b", text, re.IGNORECASE)
        return found[-1].upper() if found else None
    match = re.match(rf"\W*(?:option\W*)?([{allowed}])\b", text, re.IGNORECASE)
    return match[1].upper() if match else None
