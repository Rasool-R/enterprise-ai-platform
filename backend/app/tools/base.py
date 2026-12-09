"""Base tool abstractions, risk classification, and MCP/OpenAI schema exporters."""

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


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured outcome of a validated tool invocation."""

    tool_name: str
    success: bool
    output: dict[str, Any] = field(default_factory=dict)
    requires_approval: bool = False
    error: str | None = None


class BaseTool(ABC, Generic[InputT]):
    """Abstract base class for strictly typed, permission-checked enterprise tools."""

    name: str
    description: str
    risk_level: ToolRiskLevel
    required_permission: Permission
    requires_approval: bool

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
