"""Citation-grounded answer generator with a minimal, pluggable local-LLM interface.

Defaults to `ExtractiveStubLLM` so the full pipeline and tests run end-to-end without
requiring a running LLM server. When a local OpenAI-compatible server (Ollama, vLLM,
llama.cpp) is ready, plug in `OpenAICompatibleLLM(base_url=..., model=...)`.
"""

import logging
import time
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from domain import Answer, SearchResult
from generation.citations import citations_for, format_citation
from generation.prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)
_RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


class LLMClient(Protocol):
    """Minimal chat-completion interface for local or remote LLM backends."""

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class ExtractiveStubLLM:
    """Deterministic zero-dependency stub used until the local LLM backend is wired."""

    def __init__(self, max_excerpt_chars: int = 600) -> None:
        self.max_excerpt_chars = max_excerpt_chars

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        # Surface the question and compact numbered excerpts so retrieval quality can be inspected.
        marker = "\n\nQuestion:\n"
        if marker in user_prompt:
            context_part, question_part = user_prompt.split(marker, 1)
        else:
            context_part, question_part = user_prompt, ""
        excerpts = [
            block.strip()[: self.max_excerpt_chars]
            for block in context_part.removeprefix("Context:\n").split("\n\n---\n\n")
            if block.strip()
        ]
        body = "\n\n".join(excerpts)
        return f"[Stub LLM — retrieval preview for '{question_part.strip()}']\n\n{body}"


class OpenAICompatibleLLM:
    """Minimal client for OpenAI-compatible servers (Ollama, vLLM, llama.cpp, hosted agent APIs)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float | None = 0.0,
        timeout: float = 120.0,
        send_system_prompt: bool = True,
        max_retries: int = 2,
    ) -> None:
        normalized = base_url.rstrip("/")
        if normalized.endswith("/chat/completions"):
            normalized = normalized.removesuffix("/chat/completions").rstrip("/")
        api_base = normalized if normalized.endswith("/v1") else f"{normalized}/v1"
        self.models_endpoint = f"{api_base}/models"
        self.endpoint = f"{api_base}/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.send_system_prompt = send_system_prompt
        self.max_retries = max(0, int(max_retries))

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | list[Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.request(
                    method,
                    url,
                    json=payload,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(float(attempt + 1))
                    continue
                raise

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                logger.warning(
                    "LLM endpoint %s returned HTTP %d (attempt %d/%d); retrying...",
                    url,
                    response.status_code,
                    attempt + 1,
                    self.max_retries + 1,
                )
                time.sleep(float(attempt + 1))
                continue

            if response.status_code in {401, 403}:
                raise RuntimeError(
                    f"LLM API authentication failed (HTTP {response.status_code}) at {url}. "
                    "Check `LLM_API_KEY` in `.env`."
                )
            if response.status_code == 404:
                raise RuntimeError(
                    f"LLM endpoint or model/agent not found (HTTP 404) at {url} "
                    f"(model='{self.model}'). Check `LLM_BASE_URL` and `LLM_MODEL` in `.env`."
                )
            if response.status_code in {400, 422}:
                detail = response.text.strip()[:300]
                raise RuntimeError(
                    f"LLM API rejected request (HTTP {response.status_code}): {detail}. "
                    "If using an agent endpoint, try setting `LLM_SEND_SYSTEM_PROMPT=false` "
                    "and leaving `LLM_TEMPERATURE=` empty in `.env`."
                )
            response.raise_for_status()
            try:
                return response.json()
            except ValueError as exc:
                snippet = response.text.strip()[:200]
                raise RuntimeError(
                    f"LLM API returned non-JSON response (HTTP {response.status_code}) at {url}: "
                    f"{snippet!r}"
                ) from exc

        assert last_exc is not None
        raise last_exc

    def list_models(self) -> list[dict[str, Any]]:
        """Query `GET <base_url>/models` and normalize the returned model/agent entries."""
        data = self._request_with_retry("GET", self.models_endpoint)
        raw_items = data.get("data", []) if isinstance(data, dict) else data
        if not isinstance(raw_items, list):
            return []
        models: list[dict[str, Any]] = []
        for item in raw_items:
            if isinstance(item, str):
                models.append({"id": item})
            elif isinstance(item, dict):
                models.append(item)
        return models

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        sys_txt = system_prompt.strip()
        if self.send_system_prompt and sys_txt:
            messages = [
                {"role": "system", "content": sys_txt},
                {"role": "user", "content": user_prompt},
            ]
        else:
            combined = f"{sys_txt}\n\n{user_prompt}" if sys_txt else user_prompt
            messages = [{"role": "user", "content": combined}]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        data = self._request_with_retry("POST", self.endpoint, payload=payload)
        if not isinstance(data, dict) or not data.get("choices"):
            raise RuntimeError(
                f"Unexpected LLM response from {self.endpoint}: missing 'choices' key."
            )
        choice0 = data["choices"][0]
        content = (
            choice0.get("message", {}).get("content")
            if isinstance(choice0, dict) and isinstance(choice0.get("message"), dict)
            else None
        )
        if content is None or not str(content).strip():
            raise RuntimeError(
                f"Unexpected LLM response from {self.endpoint}: missing or empty message content."
            )
        return str(content).strip()


class GroundedGenerator:
    """Synthesizes a citation-grounded `Answer` from reranked `SearchResult` parent chunks."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        *,
        max_context_chars: int | None = 16000,
    ) -> None:
        self.llm: LLMClient = llm or ExtractiveStubLLM()
        self.max_context_chars = max_context_chars

    def generate(self, question: str, results: Sequence[SearchResult]) -> Answer:
        result_list = list(results)
        if not result_list:
            return Answer(
                text="I could not find supporting information in the indexed documents.",
                citations=[],
                retrieved_results=[],
            )

        user_prompt = build_user_prompt(
            question, result_list, max_context_chars=self.max_context_chars
        )
        text = self.llm.complete(SYSTEM_PROMPT, user_prompt)
        citations = citations_for(result_list)
        return Answer(
            text=text,
            citations=citations,
            retrieved_results=result_list,
        )

    @staticmethod
    def format_references(answer: Answer) -> str:
        return "\n".join(
            f"[{idx}] {format_citation(c)}" for idx, c in enumerate(answer.citations, start=1)
        )
