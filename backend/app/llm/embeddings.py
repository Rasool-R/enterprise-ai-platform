"""Embedding provider protocol and OpenAI-compatible HTTP implementation."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx
import structlog

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError

logger = structlog.get_logger("app.llm.embeddings")

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    """Vectors, model provenance, and token/cost accounting for an embedding call."""

    vectors: tuple[tuple[float, ...], ...]
    model_name: str
    model_version: str
    dimension: int
    prompt_tokens: int
    estimated_cost_usd: float


class EmbeddingProvider(Protocol):
    """Interface implemented by hosted or local multilingual embedding backends."""

    @property
    def model_name(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    async def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        """Generate dense vector embeddings for the provided texts."""
        ...


class OpenAICompatibleEmbeddingProvider:
    """OpenAI-compatible HTTP embedding provider with batching, timeouts, and retries."""

    def __init__(
        self,
        *,
        api_base_url: str,
        api_key: str,
        model_name: str,
        model_version: str,
        dimension: int,
        batch_size: int = 64,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        cost_per_1m_tokens: float = 0.02,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_base_url = api_base_url.rstrip("/")
        self._api_key = api_key
        self._model_name = model_name
        self._model_version = model_version
        self._dimension = dimension
        self._batch_size = batch_size
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._cost_per_1m_tokens = cost_per_1m_tokens
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        """Embed a sequence of texts in bounded batches and verify output dimensions."""
        if not texts:
            return EmbeddingBatchResult(
                vectors=(),
                model_name=self._model_name,
                model_version=self._model_version,
                dimension=self._dimension,
                prompt_tokens=0,
                estimated_cost_usd=0.0,
            )

        if not self._api_key:
            raise ServiceUnavailableError(
                "Embedding provider API key is not configured "
                "(set EMBEDDING_API_KEY or LLM_API_KEY)."
            )

        all_vectors: list[tuple[float, ...]] = []
        total_tokens = 0

        async with httpx.AsyncClient(
            timeout=self._timeout_seconds,
            transport=self._transport,
        ) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                vectors, batch_tokens = await self._embed_batch(client, batch)
                all_vectors.extend(vectors)
                total_tokens += batch_tokens

        estimated_cost = round((total_tokens / 1_000_000.0) * self._cost_per_1m_tokens, 8)
        return EmbeddingBatchResult(
            vectors=tuple(all_vectors),
            model_name=self._model_name,
            model_version=self._model_version,
            dimension=self._dimension,
            prompt_tokens=total_tokens,
            estimated_cost_usd=estimated_cost,
        )

    async def _embed_batch(
        self,
        client: httpx.AsyncClient,
        batch: list[str],
    ) -> tuple[list[tuple[float, ...]], int]:
        url = f"{self._api_base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self._model_name,
            "input": batch,
            "dimensions": self._dimension,
        }

        last_error: str = "Unknown embedding request failure."
        for attempt in range(self._max_retries + 1):
            try:
                response = await client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}"
                if attempt < self._max_retries:
                    await asyncio.sleep(self._backoff_base_seconds * (2**attempt))
                    continue
                logger.warning("embedding_request_transport_failed", error_type=last_error)
                raise ServiceUnavailableError("Embedding provider request failed.") from exc

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                await asyncio.sleep(self._backoff_base_seconds * (2**attempt))
                continue

            if response.status_code >= 400:
                logger.warning("embedding_request_http_error", status_code=response.status_code)
                raise ServiceUnavailableError(
                    f"Embedding provider returned HTTP {response.status_code}."
                )

            return self._parse_response(response.json(), expected_count=len(batch))

        raise ServiceUnavailableError(last_error)

    def _parse_response(
        self,
        body: object,
        *,
        expected_count: int,
    ) -> tuple[list[tuple[float, ...]], int]:
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise ServiceUnavailableError("Embedding provider returned malformed response payload.")

        raw_items = body["data"]
        if len(raw_items) != expected_count:
            raise ServiceUnavailableError(
                "Embedding provider returned an unexpected number of vectors."
            )

        indexed_vectors: dict[int, tuple[float, ...]] = {}
        for pos, item in enumerate(raw_items):
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise ServiceUnavailableError("Embedding item missing numeric vector.")
            raw_index = item.get("index", pos)
            idx = int(raw_index) if isinstance(raw_index, int) else pos
            raw_vec = item["embedding"]
            if len(raw_vec) != self._dimension:
                raise ServiceUnavailableError(
                    f"Embedding dimension mismatch: expected {self._dimension}, got {len(raw_vec)}."
                )
            indexed_vectors[idx] = tuple(float(v) for v in raw_vec)

        ordered = [indexed_vectors[i] for i in range(expected_count) if i in indexed_vectors]
        if len(ordered) != expected_count:
            raise ServiceUnavailableError("Embedding response indices are incomplete.")

        usage = body.get("usage")
        prompt_tokens = 0
        if isinstance(usage, dict):
            raw_tokens = usage.get("prompt_tokens", usage.get("total_tokens", 0))
            if isinstance(raw_tokens, int) and raw_tokens >= 0:
                prompt_tokens = raw_tokens

        return ordered, prompt_tokens


def build_embedding_provider(settings: Settings) -> OpenAICompatibleEmbeddingProvider:
    """Build the configured EmbeddingProvider from validated application settings."""
    return OpenAICompatibleEmbeddingProvider(
        api_base_url=settings.resolved_embedding_api_base_url,
        api_key=settings.resolved_embedding_api_key,
        model_name=settings.embedding_model,
        model_version=settings.embedding_model_version,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
        cost_per_1m_tokens=settings.embedding_cost_per_1m_tokens,
    )
