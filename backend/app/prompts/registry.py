"""Loader and registry for versioned JSON prompt templates."""

import json
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class PromptTemplate(BaseModel):
    """Validated, versioned prompt definition stored on disk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_id: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=1)
    system_template: str = Field(min_length=1)
    user_template: str = Field(min_length=1)


_PROMPTS_DIR = Path(__file__).resolve().parent


def _parse_version_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for segment in version.split("."):
        try:
            parts.append(int(segment))
        except ValueError:
            parts.append(0)
    return tuple(parts)


@lru_cache(maxsize=1)
def _load_all_prompts() -> dict[tuple[str, str], PromptTemplate]:
    catalog: dict[tuple[str, str], PromptTemplate] = {}
    for path in sorted(_PROMPTS_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        template = PromptTemplate.model_validate(payload)
        key = (template.prompt_id, template.version)
        if key in catalog:
            raise ValueError(
                f"Duplicate prompt definition for {template.prompt_id}@{template.version}."
            )
        catalog[key] = template
    return catalog


def get_prompt(prompt_id: str, version: str | None = None) -> PromptTemplate:
    """Return a specific versioned prompt or the highest version for prompt_id."""
    catalog = _load_all_prompts()
    if version is not None:
        key = (prompt_id, version)
        if key not in catalog:
            raise KeyError(f"Prompt '{prompt_id}' version '{version}' was not found.")
        return catalog[key]

    matches = [tpl for (pid, _ver), tpl in catalog.items() if pid == prompt_id]
    if not matches:
        raise KeyError(f"Prompt '{prompt_id}' was not found.")
    matches.sort(key=lambda tpl: _parse_version_key(tpl.version), reverse=True)
    return matches[0]


def list_prompts() -> list[PromptTemplate]:
    """Return all registered prompt templates sorted by ID and version."""
    catalog = _load_all_prompts()
    return sorted(
        catalog.values(),
        key=lambda tpl: (tpl.prompt_id, _parse_version_key(tpl.version)),
    )
