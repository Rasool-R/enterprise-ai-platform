"""Storage backend protocol and tenant-scoped key helpers."""

import hashlib
import uuid
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class StoredObject:
    """Metadata returned after storing a binary payload."""

    storage_key: str
    size_bytes: int
    sha256: str


class StorageBackend(Protocol):
    """Abstract interface for binary document storage (local volume or S3-compatible)."""

    def save(self, storage_key: str, data: bytes) -> StoredObject:
        """Persist bytes under the given key and return stored object metadata."""
        ...

    def read(self, storage_key: str) -> bytes:
        """Read raw bytes stored under the given key."""
        ...

    def delete(self, storage_key: str) -> bool:
        """Delete the stored object if it exists; return True when removed."""
        ...

    def exists(self, storage_key: str) -> bool:
        """Return True if an object exists at the given key."""
        ...


def compute_sha256(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of binary data."""
    return hashlib.sha256(data).hexdigest()


def build_storage_key(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    extension: str,
) -> str:
    """Build a deterministic, tenant-partitioned object key free of user-supplied paths."""
    clean_ext = extension.lstrip(".").lower()
    suffix = f".{clean_ext}" if clean_ext else ""
    return f"{organization_id}/{document_id}/original{suffix}"
