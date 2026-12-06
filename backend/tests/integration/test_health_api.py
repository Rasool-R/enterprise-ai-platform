"""HTTPX API tests for health, readiness, request IDs, and error formatting."""

import uuid

from httpx import AsyncClient

from tests.conftest import FakeReadinessChecker


async def test_health_returns_ok_and_generated_request_id(client: AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    request_id = response.headers.get("X-Request-ID")
    assert request_id is not None
    uuid.UUID(request_id)

    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"


async def test_health_echoes_valid_request_id(client: AsyncClient) -> None:
    response = await client.get("/health", headers={"X-Request-ID": "trace-abc_01"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-abc_01"


async def test_health_replaces_unsafe_request_id(client: AsyncClient) -> None:
    response = await client.get("/health", headers={"X-Request-ID": "invalid id!"})

    assert response.status_code == 200
    returned_id = response.headers["X-Request-ID"]
    assert returned_id != "invalid id!"
    uuid.UUID(returned_id)


async def test_ready_returns_200_when_dependencies_are_healthy(client: AsyncClient) -> None:
    response = await client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["postgres"]["status"] == "ok"
    assert body["checks"]["redis"]["status"] == "ok"


async def test_ready_returns_503_when_dependency_fails(
    client: AsyncClient,
    fake_readiness_checker: FakeReadinessChecker,
) -> None:
    fake_readiness_checker.ready = False

    response = await client.get("/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["redis"]["status"] == "error"


async def test_unknown_route_returns_structured_404_with_request_id(client: AsyncClient) -> None:
    response = await client.get("/non-existent-route", headers={"X-Request-ID": "req-404"})

    assert response.status_code == 404
    body = response.json()
    assert body["error_code"] == "http_404"
    assert body["request_id"] == "req-404"
