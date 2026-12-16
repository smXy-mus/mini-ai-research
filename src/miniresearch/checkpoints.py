"""Immutable model/training checkpoint manifests built on ArtifactStore."""
from __future__ import annotations

import json
import os
import uuid
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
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

    def restore_training_checkpoint(
        self,
        checkpoint_id: str,
        destination: Path,
        expected_compatibility: dict[str, object],
    ) -> Path:
        """Verify compatibility and safely extract a training checkpoint for Trainer resume."""
        manifest = self.validate_resume(checkpoint_id, expected_compatibility)
        reference = ArtifactRef(**manifest.artifact)
        archive_path = self.store.resolve(reference)
        destination = destination.expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        restore_path = destination / f"checkpoint-{manifest.step}"
        if restore_path.exists():
            raise FileExistsError(f"Resume destination already exists: {restore_path}")
        temporary = destination / f".{manifest.checkpoint_id}.extracting"
        temporary.mkdir()
        try:
            with zipfile.ZipFile(archive_path, "r") as bundle:
                for member in bundle.infolist():
                    member_path = PurePosixPath(member.filename)
                    if (
                        member_path.is_absolute()
                        or ".." in member_path.parts
                        or "\\" in member.filename
                        or (member_path.parts and ":" in member_path.parts[0])
                    ):
                        raise ValueError("Checkpoint archive contains an unsafe path")
                    unix_mode = member.external_attr >> 16
                    file_type = unix_mode & 0o170000
                    if file_type not in {0, 0o100000, 0o040000}:
                        raise ValueError("Checkpoint archive contains a non-regular file")
                bundle.extractall(temporary)
            os.replace(temporary, restore_path)
            return restore_path
        except Exception:
            if temporary.exists():
                import shutil

                shutil.rmtree(temporary)
            raise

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
            if key != "run_id" and manifest.compatibility.get(key) != value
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
