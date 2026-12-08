"""Offline unit tests for OpenAI-compatible LLM client (Ollama, vLLM, hosted agent APIs)."""

from typing import Any

import httpx
import pytest

from config import Settings
from generation.generator import ExtractiveStubLLM, OpenAICompatibleLLM
from pipeline import build_llm_client


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or (str(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("POST", "https://example.test/api/agents/v1/chat/completions")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("HTTP error", request=req, response=resp)


def test_url_normalization_and_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def _fake_request(method: str, url: str, **kwargs: Any) -> _FakeResponse:
        captured.append({"method": method, "url": url, **kwargs})
        return _FakeResponse(200, {"choices": [{"message": {"content": "Grounded answer [1]"}}]})

    monkeypatch.setattr(httpx, "request", _fake_request)

    llm = OpenAICompatibleLLM(
        base_url="https://chat.example.com/api/agents/v1/",
        model="agent-123",
        api_key="secret-token",
    )
    assert llm.endpoint == "https://chat.example.com/api/agents/v1/chat/completions"
    assert llm.models_endpoint == "https://chat.example.com/api/agents/v1/models"

    reply = llm.complete("System instructions.", "User question.")
    assert reply == "Grounded answer [1]"
    assert captured[0]["headers"]["Authorization"] == "Bearer secret-token"
    assert captured[0]["json"] == {
        "model": "agent-123",
        "messages": [
            {"role": "system", "content": "System instructions."},
            {"role": "user", "content": "User question."},
        ],
        "temperature": 0.0,
    }


def test_agent_mode_merges_system_prompt_and_omits_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def _fake_request(method: str, url: str, **kwargs: Any) -> _FakeResponse:
        captured.append({"method": method, "url": url, **kwargs})
        return _FakeResponse(200, {"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(httpx, "request", _fake_request)

    llm = OpenAICompatibleLLM(
        base_url="https://chat.example.com/api/agents/v1",
        model="agent-456",
        api_key="tok",
        temperature=None,
        send_system_prompt=False,
    )
    assert llm.complete("Ground strictly.", "Question?") == "OK"
    sent = captured[0]["json"]
    assert "temperature" not in sent
    assert len(sent["messages"]) == 1
    assert sent["messages"][0]["role"] == "user"
    assert "Ground strictly." in sent["messages"][0]["content"]
    assert "Question?" in sent["messages"][0]["content"]


def test_list_models_handles_openai_dict_and_plain_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx,
        "request",
        lambda *a, **kw: _FakeResponse(
            200, {"data": [{"id": "agent-1", "name": "Engineering Agent"}]}
        ),
    )
    llm = OpenAICompatibleLLM(base_url="https://chat.example.com/api/agents/v1", model="agent-1")
    assert llm.list_models() == [{"id": "agent-1", "name": "Engineering Agent"}]

    monkeypatch.setattr(httpx, "request", lambda *a, **kw: _FakeResponse(200, ["agent-a"]))
    assert llm.list_models() == [{"id": "agent-a"}]


def test_retry_on_429_and_friendly_errors_on_401_404(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def _flaky(*a: Any, **kw: Any) -> _FakeResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResponse(429, text="rate limited")
        return _FakeResponse(200, {"choices": [{"message": {"content": "Recovered"}}]})

    monkeypatch.setattr(httpx, "request", _flaky)
    monkeypatch.setattr("generation.generator.time.sleep", lambda _s: None)
    llm = OpenAICompatibleLLM(
        base_url="https://chat.example.com/api/agents/v1", model="agent-1", max_retries=2
    )
    assert llm.complete("sys", "hi") == "Recovered"
    assert calls["n"] == 2

    monkeypatch.setattr(httpx, "request", lambda *a, **kw: _FakeResponse(401, text="Unauthorized"))
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        llm.complete("sys", "hi")

    monkeypatch.setattr(httpx, "request", lambda *a, **kw: _FakeResponse(404, text="Not Found"))
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        llm.complete("sys", "hi")


def test_settings_empty_temperature_and_build_llm_client() -> None:
    cfg = Settings(
        llm_base_url="https://chat.example.com/api/agents/v1",
        llm_model="agent-99",
        llm_api_key="tok",
        llm_temperature="",  # type: ignore[arg-type]
        llm_send_system_prompt=False,
    )
    assert cfg.llm_temperature is None
    client = build_llm_client(cfg)
    assert isinstance(client, OpenAICompatibleLLM)
    assert client.temperature is None
    assert client.send_system_prompt is False

    stub_cfg = Settings(llm_base_url=None, llm_model=None)
    assert isinstance(build_llm_client(stub_cfg), ExtractiveStubLLM)


def test_format_citation_includes_pages_and_section() -> None:
    from domain import Citation
    from generation.citations import format_citation

    full = Citation(
        document_id="doc1",
        source_path="General/05_Uitvoering/Bestek.pdf",
        page_numbers=[4, 5],
        section_header="4.2 Deuren",
    )
    assert format_citation(full) == "[General/05_Uitvoering/Bestek.pdf, Pages 4, 5, 4.2 Deuren]"

    minimal = Citation(document_id="doc2", source_path="Sheet.xlsx")
    assert format_citation(minimal) == "[Sheet.xlsx]"


def test_5xx_retry_exhaustion_and_timeout_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("generation.generator.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def _always_503(*a: Any, **kw: Any) -> _FakeResponse:
        calls["n"] += 1
        return _FakeResponse(503, text="Service Unavailable")

    monkeypatch.setattr(httpx, "request", _always_503)
    llm = OpenAICompatibleLLM(
        base_url="https://ingenium.wonka.chat/api/agents/v1", model="agent-1", max_retries=2
    )
    with pytest.raises(httpx.HTTPStatusError):
        llm.complete("sys", "hi")
    assert calls["n"] == 3

    timeout_calls = {"n": 0}

    def _always_timeout(*a: Any, **kw: Any) -> _FakeResponse:
        timeout_calls["n"] += 1
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "request", _always_timeout)
    with pytest.raises(httpx.ReadTimeout):
        llm.complete("sys", "hi")
    assert timeout_calls["n"] == 3


def test_non_json_and_empty_content_raise_clear_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class _HtmlResponse(_FakeResponse):
        def json(self) -> Any:
            raise ValueError("Expecting value")

    monkeypatch.setattr(
        httpx, "request", lambda *a, **kw: _HtmlResponse(200, text="<html>Bad Gateway</html>")
    )
    llm = OpenAICompatibleLLM(
        base_url="https://ingenium.wonka.chat/api/agents/v1", model="agent-1", max_retries=0
    )
    with pytest.raises(RuntimeError, match="non-JSON"):
        llm.complete("sys", "hi")

    monkeypatch.setattr(httpx, "request", lambda *a, **kw: _FakeResponse(200, {"choices": []}))
    with pytest.raises(RuntimeError, match="missing 'choices'"):
        llm.complete("sys", "hi")

    monkeypatch.setattr(
        httpx,
        "request",
        lambda *a, **kw: _FakeResponse(200, {"choices": [{"message": {"content": "   "}}]}),
    )
    with pytest.raises(RuntimeError, match="missing or empty message content"):
        llm.complete("sys", "hi")


def test_build_user_prompt_truncates_oversized_chunks() -> None:
    from domain import DocumentMetadata, ParentChunk, SearchResult
    from generation.prompts import build_user_prompt

    big_chunk = ParentChunk(
        id="p1",
        document_id="doc1",
        parent_index=0,
        text="A" * 5000,
        page_numbers=[1],
        section_header="Specs",
        metadata=DocumentMetadata(source_path="Spec.pdf", project="12345.001"),
    )
    res = SearchResult(parent_chunk=big_chunk, score=0.9, matched_child_id="c1")
    prompt = build_user_prompt("What is A?", [res], max_context_chars=600)
    assert "[1] Source: Spec.pdf" in prompt
    assert "[...truncated]" in prompt
    assert len(prompt) < 1000
