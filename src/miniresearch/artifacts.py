"""Local content-addressed artifact storage with verified atomic publication."""
from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path


class ArtifactIntegrityError(ValueError):
    """Raised when source bytes do not match the declared digest."""


@dataclass(frozen=True)
class ArtifactRef:
    sha256: str
    size_bytes: int
    storage_path: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class ArtifactStore:
    """Publishes files under objects/sha256/<prefix>/<digest> without overwrites."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.staging = self.root / ".staging"
        self.objects = self.root / "objects" / "sha256"
        self.staging.mkdir(parents=True, exist_ok=True)
        self.objects.mkdir(parents=True, exist_ok=True)

    def publish_file(self, source: Path, expected_sha256: str) -> ArtifactRef:
        source = source.expanduser()
        if source.is_symlink() or not source.is_file():
            raise ValueError("Artifact source must be a regular, non-symlink file")
        expected = expected_sha256.lower()
        if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
            raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")

        temporary = self.staging / f"{uuid.uuid4().hex}.partial"
        digest = hashlib.sha256()
        size = 0
        try:
            with source.open("rb") as input_stream, temporary.open("xb") as output_stream:
                for chunk in iter(lambda: input_stream.read(1024 * 1024), b""):
                    output_stream.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                output_stream.flush()
                os.fsync(output_stream.fileno())
            actual = digest.hexdigest()
            if actual != expected:
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch: expected {expected}, received {actual}"
                )

            destination_dir = self.objects / actual[:2]
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination = destination_dir / actual
            if destination.exists():
                if not destination.is_file() or sha256_file(destination) != actual:
                    raise ArtifactIntegrityError("Existing content-addressed object is corrupt")
                temporary.unlink()
            else:
                os.replace(temporary, destination)
                _fsync_directory(destination_dir)
            return ArtifactRef(
                sha256=actual,
                size_bytes=size,
                storage_path=str(destination.relative_to(self.root)),
            )
        finally:
            if temporary.exists():
                temporary.unlink()

    def resolve(self, reference: ArtifactRef) -> Path:
        candidate = (self.root / reference.storage_path).resolve()
        if self.root not in candidate.parents:
            raise ValueError("Artifact reference escapes the configured storage root")
        if (
            not candidate.is_file()
            or candidate.stat().st_size != reference.size_bytes
            or sha256_file(candidate) != reference.sha256
        ):
            raise ArtifactIntegrityError("Artifact is missing or failed checksum verification")
        return candidate
