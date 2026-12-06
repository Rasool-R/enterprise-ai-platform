"""Unit tests for Settings validation rules."""

import pytest
from app.core.config import Settings
from pydantic import ValidationError


def test_settings_rejects_invalid_api_prefix() -> None:
    with pytest.raises(ValidationError):
        Settings(api_v1_prefix="api/v1")


def test_settings_rejects_non_postgres_database_url() -> None:
    with pytest.raises(ValidationError):
        Settings(database_url="sqlite:///./local.db")


def test_settings_rejects_debug_in_production() -> None:
    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            debug=True,
            database_url="postgresql+psycopg://prod_user:strong_secret@db:5432/app",
        )


def test_settings_rejects_default_credential_in_production() -> None:
    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            debug=False,
            database_url="postgresql+psycopg://app_user:change_me_local_only@db:5432/app",
        )


def test_cors_origin_list_normalizes_origins() -> None:
    settings = Settings(cors_origins=" http://localhost:5173 , , https://app.example.com ")
    assert settings.cors_origin_list == [
        "http://localhost:5173",
        "https://app.example.com",
    ]
