"""Base tool abstractions, risk classification, canonical payload hashing, and schema export."""

import hashlib
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.roles import Permission
from app.core.config import Settings
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend

InputT = TypeVar("InputT", bound=BaseModel)


class ToolRiskLevel(StrEnum):
    """Risk classification governing approval and RBAC policies for tool calls."""

    READ_ONLY = "read_only"
    MUTATING = "mutating"
    HIGH_IMPACT = "high_impact"


def compute_canonical_payload_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON."""
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_approval_payload_hash(
    *,
    organization_id: uuid.UUID,
    workflow_run_id: uuid.UUID,
    tool_name: str,
    tool_arguments: dict[str, Any],
) -> str:
    """Bind an approval hash to the tenant, workflow run, tool name, and validated arguments."""
    return compute_canonical_payload_hash(
        {
            "organization_id": str(organization_id),
            "workflow_run_id": str(workflow_run_id),
            "tool_name": tool_name,
            "tool_arguments": tool_arguments,
        }
    )


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Tenant-scoped runtime dependencies injected into every tool invocation."""

    tenant: TenantContext
    session: AsyncSession
    settings: Settings
    embedding_provider: EmbeddingProvider
    llm_provider: LLMProvider
    storage: StorageBackend
    approved: bool = False
    workflow_run_id: uuid.UUID | None = None
    approval_request_id: uuid.UUID | None = None
    record_execution: bool = False


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured outcome of a validated tool invocation."""

    tool_name: str
    success: bool
    output: dict[str, Any] = field(default_factory=dict)
    requires_approval: bool = False
    error: str | None = None
    duration_ms: float = 0.0


class BaseTool(ABC, Generic[InputT]):
    """Abstract base class for strictly typed, permission-checked enterprise tools."""

    name: str
    description: str
    risk_level: ToolRiskLevel
    required_permission: Permission
    requires_approval: bool
    timeout_seconds: float | None = None

    @property
    @abstractmethod
    def input_model(self) -> type[InputT]:
        """Return the Pydantic input model validating tool arguments."""
        ...

    @abstractmethod
    async def run(self, params: InputT, ctx: ToolExecutionContext) -> dict[str, Any]:
        """Execute the tool with validated parameters inside the active tenant scope."""
        ...

    def to_mcp_schema(self) -> dict[str, Any]:
        """Export an MCP-compatible tool descriptor with JSON Schema and risk annotations."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_model.model_json_schema(),
            "annotations": {
                "readOnlyHint": self.risk_level == ToolRiskLevel.READ_ONLY,
                "destructiveHint": self.risk_level == ToolRiskLevel.HIGH_IMPACT,
                "requiresApproval": self.requires_approval,
                "riskLevel": self.risk_level.value,
                "requiredPermission": self.required_permission.value,
            },
        }

    def to_openai_tool(self) -> dict[str, Any]:
        """Export an OpenAI-compatible function-calling schema for LLM tool selection."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }
