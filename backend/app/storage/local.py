"""Local filesystem implementation of StorageBackend with path-traversal guards."""

from pathlib import Path

from app.storage.base import StoredObject, compute_sha256


class LocalStorageBackend:
    """Store binary documents under a confined root directory."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        """Return the resolved storage root directory."""
        return self._root

    def _resolve_path(self, storage_key: str) -> Path:
        if not storage_key or storage_key.startswith(("/", "\\")):
            raise ValueError("Storage key must be a non-empty relative path.")
        candidate = (self._root / storage_key).resolve()
        try:
            candidate.relative_to(self._root)
        except ValueError as exc:
            raise ValueError("Storage key escapes configured storage root.") from exc
        return candidate

    def save(self, storage_key: str, data: bytes) -> StoredObject:
        """Write binary payload atomically under the tenant-partitioned key."""
        target = self._resolve_path(storage_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target.with_suffix(f"{target.suffix}.tmp")
        try:
            temp_path.write_bytes(data)
            temp_path.replace(target)
        finally:
            if temp_path.exists():
                temp_path.unlink()

        return StoredObject(
            storage_key=storage_key,
            size_bytes=len(data),
            sha256=compute_sha256(data),
        )

    def read(self, storage_key: str) -> bytes:
        """Read stored bytes from disk."""
        target = self._resolve_path(storage_key)
        if not target.is_file():
            raise FileNotFoundError(f"Stored object not found: {storage_key}")
        return target.read_bytes()

    def delete(self, storage_key: str) -> bool:
        """Remove stored object and prune empty parent directories inside root."""
        target = self._resolve_path(storage_key)
        if not target.is_file():
            return False
        target.unlink()
        parent = target.parent
        while parent != self._root:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
        return True

    def exists(self, storage_key: str) -> bool:
        """Return True if the object file exists on disk."""
        target = self._resolve_path(storage_key)
        return target.is_file()
