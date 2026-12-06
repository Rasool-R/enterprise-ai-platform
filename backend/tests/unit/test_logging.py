"""Unit tests for request ID context and sensitive-field redaction."""

from typing import Any

from app.core.logging import (
    _redact_sensitive_fields,
    get_request_id,
    reset_request_id,
    set_request_id,
)


def test_request_id_context_lifecycle() -> None:
    assert get_request_id() is None
    token = set_request_id("req-test-123")
    try:
        assert get_request_id() == "req-test-123"
    finally:
        reset_request_id(token)
    assert get_request_id() is None


def test_sensitive_fields_are_redacted_recursively() -> None:
    payload: dict[str, Any] = {
        "event": "test_event",
        "password": "secret-password",
        "document_content": "confidential contract text",
        "nested": {
            "api_key": "sk-test-123",
            "safe_field": "ok",
        },
        "items": [
            {"access_token": "tok-abc", "id": 1},
        ],
    }

    redacted = _redact_sensitive_fields(None, "info", payload)

    assert redacted["event"] == "test_event"
    assert redacted["password"] == "[REDACTED]"
    assert redacted["document_content"] == "[REDACTED]"
    assert redacted["nested"]["api_key"] == "[REDACTED]"
    assert redacted["nested"]["safe_field"] == "ok"
    assert redacted["items"][0]["access_token"] == "[REDACTED]"
    assert redacted["items"][0]["id"] == 1
