"""Unit tests for the OpenAI-compatible LLM chat provider and cost accounting."""

import json

import httpx
import pytest
from app.core.exceptions import ServiceUnavailableError
from app.llm.chat import ChatMessage, OpenAICompatibleLLMProvider
from fastapi import FastAPI

from tests.conftest import FakeLLMProvider


async def test_llm_provider_retries_transient_errors_and_accounts_tokens_and_cost() -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer sk-llm-test"
        body = json.loads(request.content)
        assert body["model"] == "gpt-4o-mini"
        assert body["temperature"] == 0.2
        assert body["max_tokens"] == 256
        assert len(body["messages"]) == 2

        if calls == 1:
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "  Annual leave is 20 days [1].  ",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 500,
                    "total_tokens": 1500,
                },
            },
        )

    provider = OpenAICompatibleLLMProvider(
        api_base_url="https://api.example.test/v1/",
        api_key="sk-llm-test",
        model_name="gpt-4o-mini",
        max_retries=2,
        backoff_base_seconds=0.0,
        input_cost_per_1m_tokens=0.15,
        output_cost_per_1m_tokens=0.60,
        transport=httpx.MockTransport(_handler),
    )

    result = await provider.complete(
        [
            ChatMessage(role="system", content="Answer only from context."),
            ChatMessage(role="user", content="How many annual leave days?"),
        ],
        temperature=0.2,
        max_tokens=256,
    )

    assert calls == 2
    assert result.content == "Annual leave is 20 days [1]."
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 1000
    assert result.usage.completion_tokens == 500
    assert result.usage.total_tokens == 1500
    assert result.usage.estimated_cost_usd == pytest.approx(0.00045)
    assert result.latency_ms >= 0.0


async def test_llm_provider_rejects_empty_messages_and_missing_api_key() -> None:
    provider = OpenAICompatibleLLMProvider(
        api_base_url="https://api.example.test/v1",
        api_key="",
        model_name="gpt-4o-mini",
    )

    with pytest.raises(ValueError):
        await provider.complete([])

    with pytest.raises(ServiceUnavailableError):
        await provider.complete([ChatMessage(role="user", content="hi")])


async def test_llm_provider_does_not_retry_client_errors() -> None:
    calls = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": "invalid_request"})

    provider = OpenAICompatibleLLMProvider(
        api_base_url="https://api.example.test/v1",
        api_key="sk-llm-test",
        model_name="gpt-4o-mini",
        max_retries=2,
        backoff_base_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )

    with pytest.raises(ServiceUnavailableError):
        await provider.complete([ChatMessage(role="user", content="hello")])

    assert calls == 1


async def test_llm_provider_rejects_malformed_payload_and_transport_failures() -> None:
    def _bad_payload(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {}}]})

    provider = OpenAICompatibleLLMProvider(
        api_base_url="https://api.example.test/v1",
        api_key="sk-llm-test",
        model_name="gpt-4o-mini",
        transport=httpx.MockTransport(_bad_payload),
    )
    with pytest.raises(ServiceUnavailableError):
        await provider.complete([ChatMessage(role="user", content="hello")])

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_provider = OpenAICompatibleLLMProvider(
        api_base_url="https://api.example.test/v1",
        api_key="sk-llm-test",
        model_name="gpt-4o-mini",
        max_retries=1,
        backoff_base_seconds=0.0,
        transport=httpx.MockTransport(_timeout_handler),
    )
    with pytest.raises(ServiceUnavailableError):
        await timeout_provider.complete([ChatMessage(role="user", content="hello")])


async def test_app_exposes_injected_llm_provider(
    app: FastAPI,
    fake_llm_provider: FakeLLMProvider,
) -> None:
    assert app.state.llm_provider is fake_llm_provider
    reply = await app.state.llm_provider.complete([ChatMessage(role="user", content="ping")])
    assert reply.content == "Grounded answer based on source [1]."
    assert len(fake_llm_provider.calls) == 1
