from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from miniresearch.artifacts import ArtifactIntegrityError, ArtifactRef, ArtifactStore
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
    assert manager.store.resolve(ArtifactRef(**manifest.artifact)).is_file()


def test_training_checkpoint_can_be_restored_after_compatibility_check(tmp_path):
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "trainer_state.json").write_text('{"global_step":7}', encoding="utf-8")
    (source / "optimizer.pt").write_bytes(b"optimizer-state")
    manager = CheckpointManager(tmp_path / "checkpoint-store")
    compatibility = {"model": "m1", "dataset": "d1", "world_size": 1}
    manifest = manager.create(source, "TRAINING", 7, compatibility)

    restored = manager.restore_training_checkpoint(
        manifest.checkpoint_id, tmp_path / "resume", compatibility
    )
    assert (restored / "trainer_state.json").read_text(encoding="utf-8") == '{"global_step":7}'
    assert (restored / "optimizer.pt").read_bytes() == b"optimizer-state"
    with pytest.raises(FileExistsError):
        manager.restore_training_checkpoint(
            manifest.checkpoint_id, tmp_path / "resume", compatibility
        )



def test_training_checkpoint_can_resume_in_a_new_run_with_same_compatibility(tmp_path):
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "trainer_state.json").write_text('{"global_step":9}', encoding="utf-8")
    manager = CheckpointManager(tmp_path / "checkpoint-store")
    compatibility = {
        "model_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "training_config_sha256": "c" * 64,
        "torch_version": "2.x",
        "world_size": 1,
        "run_id": "original-run",
    }
    manifest = manager.create(source, "TRAINING", 9, compatibility)
    expected = {**compatibility, "run_id": "resumed-run"}
    restored = manager.restore_training_checkpoint(
        manifest.checkpoint_id, tmp_path / "resume", expected
    )
    assert (restored / "trainer_state.json").is_file()
    with pytest.raises(CheckpointCompatibilityError, match="mismatch"):
        manager.validate_resume(
            manifest.checkpoint_id, {**expected, "dataset_sha256": "d" * 64}
        )
