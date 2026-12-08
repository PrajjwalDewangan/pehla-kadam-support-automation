from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import urllib.error
import urllib.request
from typing import Iterable

from .config import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_COMPAT_URL,
    DEFAULT_PROVIDER,
    INTENTS,
)

CLASSIFICATION_SYSTEM_PROMPT = """Classify the student WhatsApp support message (English or Hinglish) for Pehla Kadam into exactly ONE of these 8 intents:

- payment_failed: Payment failed, payment pending/stuck, or money/paisa was debited/deducted (e.g. via UPI) without the course activating.
- refund_request: Wants to cancel order, get a refund/money back, bought by mistake, or asks about refund process/eligibility.
- certificate_not_received: Certificate missing after completing course or passing test, asks when certificate will arrive, certificate download link fails, or certificate name correction.
- login_issue: Account authentication problem (OTP not coming, cannot login, user not found, forgot password, login loop, instant logout).
- course_access: Already purchased/active course content problem (specific module locked after payment, course not opening in app, videos not loading, audio missing, where to find purchased course).
- price_question: Asking course price/cost, saying course is expensive (mehenga), asking student discount, coupon/discount code, or EMI option.
- job_guarantee_question: Asking if the course guarantees a job, placement, internship, or if companies will call/hire after the course or certificate.
- stop_messages: Asking to stop sending WhatsApp messages (e.g. STOP, unsubscribe, remove number, mat bhejo message baar baar).

Return JSON with only {"intent": "<one of the 8 labels>"}."""

INTENT_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": INTENTS}},
    "required": ["intent"],
    "additionalProperties": False,
}


@dataclass
class ClassificationStats:
    total_messages: int = 0
    unique_messages_queried: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class LLMClassifier:
    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    base_url: str | None = None
    api_key: str | None = None
    timeout: int = 120
    keep_alive: str = "15m"
    _cache: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    stats: ClassificationStats = field(default_factory=ClassificationStats, init=False)

    def __post_init__(self):
        if self.provider not in {"ollama", "openai-compat"}:
            raise ValueError(f"Unsupported provider: {self.provider}")
        if not self.base_url:
            self.base_url = (
                DEFAULT_OLLAMA_URL if self.provider == "ollama" else DEFAULT_OPENAI_COMPAT_URL
            )
        self.base_url = self.base_url.rstrip("/")
        if self.provider == "openai-compat" and not self.api_key:
            self.api_key = os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")

    def _post_json(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API HTTP {exc.code} at {url}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach {self.provider} at {url}: {exc.reason}. "
                "If using Ollama on Windows, ensure `ollama serve` is running."
            ) from exc

    def _parse_intent(self, raw_text: str) -> str:
        try:
            parsed = json.loads(raw_text)
            intent = parsed.get("intent", "")
        except json.JSONDecodeError:
            match = re.search(r"\b(" + "|".join(INTENTS) + r")\b", raw_text)
            intent = match.group(1) if match else ""
        if intent not in INTENTS:
            raise ValueError(f"Model returned invalid intent {raw_text!r}")
        return intent

    def classify_one(self, message: str) -> str:
        key = str(message).strip()
        self.stats.total_messages += 1
        if key in self._cache:
            self.stats.cache_hits += 1
            return self._cache[key]

        self.stats.unique_messages_queried += 1
        if self.provider == "ollama":
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": CLASSIFICATION_SYSTEM_PROMPT},
                    {"role": "user", "content": key},
                ],
                "stream": False,
                "keep_alive": self.keep_alive,
                "format": INTENT_SCHEMA,
                "options": {"temperature": 0, "num_ctx": 1024, "num_predict": 24},
            }
            data = self._post_json(f"{self.base_url}/api/chat", payload, headers={})
            self.stats.prompt_tokens += int(data.get("prompt_eval_count", 0))
            self.stats.completion_tokens += int(data.get("eval_count", 0))
            content = data["message"]["content"]
        else:
            if not self.api_key:
                raise ValueError(
                    "Set GROQ_API_KEY / LLM_API_KEY or pass --api-key for openai-compat provider."
                )
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": CLASSIFICATION_SYSTEM_PROMPT},
                    {"role": "user", "content": key},
                ],
                "temperature": 0,
                "max_tokens": 32,
                "response_format": {"type": "json_object"},
            }
            data = self._post_json(
                f"{self.base_url}/chat/completions",
                payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            usage = data.get("usage", {})
            self.stats.prompt_tokens += int(usage.get("prompt_tokens", 0))
            self.stats.completion_tokens += int(usage.get("completion_tokens", 0))
            content = data["choices"][0]["message"]["content"]

        intent = self._parse_intent(content)
        self._cache[key] = intent
        return intent

    def predict(self, messages: Iterable[str], verbose: bool = True) -> list[str]:
        msg_list = [str(m) for m in messages]
        total = len(msg_list)
        results: list[str] = []
        for idx, msg in enumerate(msg_list, start=1):
            intent = self.classify_one(msg)
            results.append(intent)
            if verbose and (idx % 25 == 0 or idx == total):
                print(
                    f"Classified {idx}/{total} messages "
                    f"(unique LLM calls: {self.stats.unique_messages_queried}, "
                    f"cache hits: {self.stats.cache_hits})"
                )
        return results
