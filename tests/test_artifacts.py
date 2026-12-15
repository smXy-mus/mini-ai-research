from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from miniresearch.artifacts import ArtifactIntegrityError, ArtifactStore
from miniresearch.checkpoints import CheckpointCompatibilityError, CheckpointManager


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_artifact_store_publishes_verified_content_addressed_file(tmp_path):
    source = tmp_path / "weights.bin"
    source.write_bytes(b"immutable weights")
    store = ArtifactStore(tmp_path / "store")

    reference = store.publish_file(source, _digest(source))
    published = store.resolve(reference)
    assert published.read_bytes() == b"immutable weights"
    assert reference.sha256 == _digest(source)
    assert store.publish_file(source, _digest(source)) == reference


def test_artifact_store_rejects_bad_digest_and_symlink(tmp_path):
    source = tmp_path / "weights.bin"
    source.write_bytes(b"real bytes")
    store = ArtifactStore(tmp_path / "store")

    with pytest.raises(ArtifactIntegrityError):
        store.publish_file(source, "0" * 64)

    link = tmp_path / "linked.bin"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="non-symlink"):
        store.publish_file(link, _digest(source))


def test_training_checkpoint_requires_exact_compatibility_for_resume(tmp_path):
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "adapter.bin").write_bytes(b"adapter")
    (source / "optimizer.bin").write_bytes(b"optimizer")
    manager = CheckpointManager(tmp_path / "checkpoint-store")
    compatibility = {
        "model_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "optimizer": "adamw",
        "world_size": 1,
    }

    manifest = manager.create(source, "TRAINING", 120, compatibility)
    assert manifest.step == 120
    resumed = manager.validate_resume(manifest.checkpoint_id, compatibility)
    assert resumed.artifact["sha256"] == manifest.artifact["sha256"]

    with pytest.raises(CheckpointCompatibilityError, match="mismatch"):
        manager.validate_resume(
            manifest.checkpoint_id, {**compatibility, "world_size": 2}
        )


def test_model_checkpoint_is_not_accepted_as_training_resume(tmp_path):
    source = tmp_path / "model"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"model")
    manager = CheckpointManager(tmp_path / "checkpoint-store")
    manifest = manager.create(source, "MODEL", 0, {"model_sha256": "c" * 64})

    with pytest.raises(CheckpointCompatibilityError, match="weights only"):
        manager.validate_resume(manifest.checkpoint_id, {"model_sha256": "c" * 64})


def test_checkpoint_manifest_is_written_as_json_and_archive_is_verifiable(tmp_path):
    source = tmp_path / "bundle"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"step": 5}), encoding="utf-8")
    manager = CheckpointManager(tmp_path / "checkpoint-store")
    manifest = manager.create(source, "MODEL", 5, {"origin": "test"})

    restored = manager.read(manifest.checkpoint_id)
    assert restored == manifest
    assert manager.store.resolve(
        __import__("miniresearch.artifacts", fromlist=["ArtifactRef"]).ArtifactRef(
            **manifest.artifact
        )
    ).is_file()
