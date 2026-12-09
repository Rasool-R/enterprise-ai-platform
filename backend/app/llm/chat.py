"""Provider-agnostic chat completion interface and OpenAI-compatible HTTP client."""

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx
import structlog

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError

logger = structlog.get_logger("app.llm.chat")

ChatRole = Literal["system", "user", "assistant"]
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Single role-tagged message sent to a chat completion model."""

    role: ChatRole
    content: str


@dataclass(frozen=True, slots=True)
class LLMUsage:
    """Token counts and estimated USD cost for one LLM completion."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


@dataclass(frozen=True, slots=True)
class LLMCompletionResult:
    """Normalized chat completion output with provenance and usage metrics."""

    content: str
    model: str
    finish_reason: str | None
    usage: LLMUsage
    latency_ms: float


class LLMProvider(Protocol):
    """Interface implemented by hosted or self-hosted chat completion providers."""

    @property
    def model_name(self) -> str: ...

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMCompletionResult:
        """Generate a chat completion for the given message sequence."""
        ...


class OpenAICompatibleLLMProvider:
    """OpenAI-compatible HTTP chat client with retries, timeouts, and cost accounting."""

    def __init__(
        self,
        *,
        api_base_url: str,
        api_key: str,
        model_name: str,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        input_cost_per_1m_tokens: float = 0.15,
        output_cost_per_1m_tokens: float = 0.60,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_base_url = api_base_url.rstrip("/")
        self._api_key = api_key
        self._model_name = model_name
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._input_cost_per_1m_tokens = input_cost_per_1m_tokens
        self._output_cost_per_1m_tokens = output_cost_per_1m_tokens
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._model_name

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMCompletionResult:
        """Send chat messages to the configured LLM endpoint and parse usage metrics."""
        if not messages:
            raise ValueError("Chat completion requires at least one message.")

        if not self._api_key:
            raise ServiceUnavailableError(
                "LLM provider API key is not configured (set LLM_API_KEY)."
            )

        url = f"{self._api_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": (self._default_temperature if temperature is None else temperature),
            "max_tokens": (self._default_max_tokens if max_tokens is None else max_tokens),
        }

        started = time.perf_counter()
        last_error = "Unknown LLM request failure."

        async with httpx.AsyncClient(
            timeout=self._timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await client.post(url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    last_error = type(exc).__name__
                    if attempt < self._max_retries:
                        await asyncio.sleep(self._backoff_base_seconds * (2**attempt))
                        continue
                    logger.warning("llm_request_transport_failed", error_type=last_error)
                    raise ServiceUnavailableError("LLM provider request failed.") from exc

                if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                    await asyncio.sleep(self._backoff_base_seconds * (2**attempt))
                    continue

                if response.status_code >= 400:
                    logger.warning("llm_request_http_error", status_code=response.status_code)
                    raise ServiceUnavailableError(
                        f"LLM provider returned HTTP {response.status_code}."
                    )

                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                result = self._parse_response(response.json(), latency_ms=latency_ms)
                logger.info(
                    "llm_completion_succeeded",
                    model=result.model,
                    prompt_tokens=result.usage.prompt_tokens,
                    completion_tokens=result.usage.completion_tokens,
                    estimated_cost_usd=result.usage.estimated_cost_usd,
                    latency_ms=result.latency_ms,
                )
                return result

        raise ServiceUnavailableError(last_error)

    def _parse_response(self, body: object, *, latency_ms: float) -> LLMCompletionResult:
        if not isinstance(body, dict):
            raise ServiceUnavailableError("LLM provider returned malformed response payload.")

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ServiceUnavailableError("LLM provider returned no completion choices.")

        first = choices[0]
        if not isinstance(first, dict):
            raise ServiceUnavailableError("LLM choice payload is malformed.")

        message = first.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ServiceUnavailableError("LLM response missing assistant message content.")

        content = message["content"].strip()
        raw_finish = first.get("finish_reason")
        finish_reason = raw_finish if isinstance(raw_finish, str) else None
        raw_model = body.get("model")
        model = raw_model if isinstance(raw_model, str) and raw_model else self._model_name

        usage = self._parse_usage(body.get("usage"))
        return LLMCompletionResult(
            content=content,
            model=model,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )

    def _parse_usage(self, raw_usage: object) -> LLMUsage:
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        if isinstance(raw_usage, dict):
            raw_prompt = raw_usage.get("prompt_tokens", 0)
            raw_completion = raw_usage.get("completion_tokens", 0)
            raw_total = raw_usage.get("total_tokens", 0)
            if isinstance(raw_prompt, int) and raw_prompt >= 0:
                prompt_tokens = raw_prompt
            if isinstance(raw_completion, int) and raw_completion >= 0:
                completion_tokens = raw_completion
            if isinstance(raw_total, int) and raw_total >= 0:
                total_tokens = raw_total

        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens

        input_cost = (prompt_tokens / 1_000_000.0) * self._input_cost_per_1m_tokens
        output_cost = (completion_tokens / 1_000_000.0) * self._output_cost_per_1m_tokens
        return LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=round(input_cost + output_cost, 8),
        )


def build_llm_provider(settings: Settings) -> OpenAICompatibleLLMProvider:
    """Build the configured LLMProvider from validated application settings."""
    return OpenAICompatibleLLMProvider(
        api_base_url=settings.llm_api_base_url,
        api_key=settings.llm_api_key,
        model_name=settings.llm_model,
        default_temperature=settings.llm_temperature,
        default_max_tokens=settings.llm_max_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
        input_cost_per_1m_tokens=settings.llm_input_cost_per_1m_tokens,
        output_cost_per_1m_tokens=settings.llm_output_cost_per_1m_tokens,
    )
