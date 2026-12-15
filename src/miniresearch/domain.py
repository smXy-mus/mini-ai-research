"""Domain enums and guarded state transitions."""
from __future__ import annotations

from enum import StrEnum


class TaskState(StrEnum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RECOVERING = "RECOVERING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    CANCELLED = "CANCELLED"


class StageState(StrEnum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RETRY_WAIT = "RETRY_WAIT"
    RECOVERING = "RECOVERING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    CANCELLED = "CANCELLED"


class ComputeJobState(StrEnum):
    CREATED = "CREATED"
    DISPATCHING = "DISPATCHING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    RECOVERING = "RECOVERING"
    LOST = "LOST"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ArtifactState(StrEnum):
    STAGING = "STAGING"
    VALIDATING = "VALIDATING"
    PUBLISHING = "PUBLISHING"
    PUBLISHED = "PUBLISHED"
    REJECTED = "REJECTED"
    QUARANTINED = "QUARANTINED"


COMPUTE_JOB_TRANSITIONS: dict[ComputeJobState, frozenset[ComputeJobState]] = {
    ComputeJobState.CREATED: frozenset({ComputeJobState.DISPATCHING, ComputeJobState.QUEUED, ComputeJobState.CANCELLED}),
    ComputeJobState.DISPATCHING: frozenset({ComputeJobState.QUEUED, ComputeJobState.RUNNING, ComputeJobState.LOST, ComputeJobState.FAILED, ComputeJobState.CANCEL_REQUESTED}),
    ComputeJobState.QUEUED: frozenset({ComputeJobState.RUNNING, ComputeJobState.CANCEL_REQUESTED, ComputeJobState.LOST, ComputeJobState.FAILED}),
    ComputeJobState.RUNNING: frozenset({ComputeJobState.CANCEL_REQUESTED, ComputeJobState.RECOVERING, ComputeJobState.LOST, ComputeJobState.SUCCEEDED, ComputeJobState.FAILED}),
    ComputeJobState.CANCEL_REQUESTED: frozenset({ComputeJobState.CANCELLED, ComputeJobState.SUCCEEDED, ComputeJobState.FAILED, ComputeJobState.LOST, ComputeJobState.RECOVERING}),
    ComputeJobState.LOST: frozenset({ComputeJobState.RECOVERING}),
    ComputeJobState.RECOVERING: frozenset({ComputeJobState.RUNNING, ComputeJobState.SUCCEEDED, ComputeJobState.FAILED, ComputeJobState.CANCELLED, ComputeJobState.LOST}),
    ComputeJobState.SUCCEEDED: frozenset(),
    ComputeJobState.FAILED: frozenset(),
    ComputeJobState.CANCELLED: frozenset(),
}


def validate_compute_job_transition(current: ComputeJobState | str, target: ComputeJobState | str) -> None:
    source, destination = ComputeJobState(current), ComputeJobState(target)
    if destination not in COMPUTE_JOB_TRANSITIONS[source]:
        raise ValueError(f"Invalid Compute Job transition: {source} -> {destination}")


def validate_artifact_transition(current: ArtifactState | str, target: ArtifactState | str) -> None:
    source, destination = ArtifactState(current), ArtifactState(target)
    allowed = {
        ArtifactState.STAGING: {ArtifactState.VALIDATING, ArtifactState.REJECTED},
        ArtifactState.VALIDATING: {ArtifactState.PUBLISHING, ArtifactState.REJECTED, ArtifactState.QUARANTINED},
        ArtifactState.PUBLISHING: {ArtifactState.PUBLISHED, ArtifactState.REJECTED, ArtifactState.QUARANTINED},
        ArtifactState.PUBLISHED: set(),
        ArtifactState.REJECTED: set(),
        ArtifactState.QUARANTINED: set(),
    }
    if destination not in allowed[source]:
        raise ValueError(f"Invalid Artifact transition: {source} -> {destination}")
