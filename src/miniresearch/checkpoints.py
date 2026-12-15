"""Immutable model/training checkpoint manifests built on ArtifactStore."""
from __future__ import annotations

import json
import os
import uuid
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from miniresearch.artifacts import ArtifactRef, ArtifactStore


CheckpointType = Literal["MODEL", "TRAINING"]


@dataclass(frozen=True)
class CheckpointManifest:
    checkpoint_id: str
    checkpoint_type: CheckpointType
    step: int
    created_at: str
    artifact: dict[str, object]
    compatibility: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class CheckpointCompatibilityError(ValueError):
    """Raised when a training checkpoint cannot safely resume this run."""


class CheckpointManager:
    """Stores checkpoint bundles immutably and separates inference from resume state."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.store = ArtifactStore(self.root / "artifact-store")
        self.manifests = self.root / "checkpoints"
        self.manifests.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        source_directory: Path,
        checkpoint_type: CheckpointType,
        step: int,
        compatibility: dict[str, object],
    ) -> CheckpointManifest:
        original_source = source_directory.expanduser()
        if original_source.is_symlink():
            raise ValueError("Checkpoint source cannot be a symlink")
        source = original_source.resolve()
        if not source.is_dir():
            raise ValueError("Checkpoint source must be a regular directory")
        if step < 0:
            raise ValueError("Checkpoint step cannot be negative")
        if checkpoint_type == "TRAINING" and not compatibility:
            raise ValueError("Training checkpoints require compatibility metadata")
        if checkpoint_type == "MODEL" and not compatibility:
            raise ValueError("Model checkpoints require provenance metadata")

        checkpoint_id = str(uuid.uuid4())
        archive = self.store.staging / f"{checkpoint_id}.zip"
        try:
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                for path in sorted(source.rglob("*")):
                    if path.is_symlink():
                        raise ValueError("Checkpoint directories cannot contain symlinks")
                    if path.is_file():
                        bundle.write(path, path.relative_to(source).as_posix())
            with archive.open("r+b") as stream:
                os.fsync(stream.fileno())
            reference = self.store.publish_file(archive, _file_sha256(archive))
            manifest = CheckpointManifest(
                checkpoint_id=checkpoint_id,
                checkpoint_type=checkpoint_type,
                step=step,
                created_at=datetime.now(UTC).isoformat(),
                artifact=reference.to_dict(),
                compatibility=dict(compatibility),
            )
            self._publish_manifest(manifest)
            return manifest
        finally:
            if archive.exists():
                archive.unlink()

    def _publish_manifest(self, manifest: CheckpointManifest) -> Path:
        destination = self.manifests / f"{manifest.checkpoint_id}.json"
        temporary = self.manifests / f".{manifest.checkpoint_id}.tmp"
        payload = json.dumps(manifest.to_dict(), sort_keys=True, separators=(",", ":"))
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        if os.name != "nt":
            descriptor = os.open(self.manifests, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return destination

    def read(self, checkpoint_id: str) -> CheckpointManifest:
        path = (self.manifests / f"{checkpoint_id}.json").resolve()
        if path.parent != self.manifests:
            raise ValueError("Invalid checkpoint identifier")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CheckpointManifest(**payload)

    def validate_resume(
        self, checkpoint_id: str, expected_compatibility: dict[str, object]
    ) -> CheckpointManifest:
        manifest = self.read(checkpoint_id)
        if manifest.checkpoint_type != "TRAINING":
            raise CheckpointCompatibilityError(
                "A model checkpoint contains weights only and cannot resume optimizer state"
            )
        differences = {
            key: (manifest.compatibility.get(key), value)
            for key, value in expected_compatibility.items()
            if manifest.compatibility.get(key) != value
        }
        if differences:
            raise CheckpointCompatibilityError(
                f"Training checkpoint compatibility mismatch: {differences}"
            )
        reference = ArtifactRef(**manifest.artifact)
        self.store.resolve(reference)
        return manifest


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
