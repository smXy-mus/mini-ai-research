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


TASK_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.CREATED: frozenset({TaskState.QUEUED, TaskState.CANCELLED}),
    TaskState.QUEUED: frozenset({TaskState.RUNNING, TaskState.CANCEL_REQUESTED, TaskState.FAILED}),
    TaskState.RUNNING: frozenset({TaskState.CANCEL_REQUESTED, TaskState.RECOVERING, TaskState.SUCCEEDED, TaskState.FAILED}),
    TaskState.RECOVERING: frozenset({TaskState.RUNNING, TaskState.QUEUED, TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED}),
    TaskState.CANCEL_REQUESTED: frozenset({TaskState.CANCELLED, TaskState.SUCCEEDED, TaskState.FAILED, TaskState.RECOVERING}),
    TaskState.SUCCEEDED: frozenset(), TaskState.FAILED: frozenset(), TaskState.CANCELLED: frozenset(),
}

STAGE_TRANSITIONS: dict[StageState, frozenset[StageState]] = {
    StageState.CREATED: frozenset({StageState.QUEUED, StageState.CANCELLED}),
    StageState.QUEUED: frozenset({StageState.RUNNING, StageState.CANCEL_REQUESTED, StageState.FAILED}),
    StageState.RUNNING: frozenset({StageState.RETRY_WAIT, StageState.RECOVERING, StageState.SUCCEEDED, StageState.FAILED, StageState.CANCEL_REQUESTED}),
    StageState.RETRY_WAIT: frozenset({StageState.QUEUED, StageState.CANCELLED}),
    StageState.RECOVERING: frozenset({StageState.RUNNING, StageState.RETRY_WAIT, StageState.SUCCEEDED, StageState.FAILED, StageState.CANCELLED}),
    StageState.CANCEL_REQUESTED: frozenset({StageState.CANCELLED, StageState.SUCCEEDED, StageState.FAILED, StageState.RECOVERING}),
    StageState.SUCCEEDED: frozenset(), StageState.FAILED: frozenset(), StageState.CANCELLED: frozenset(),
}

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


def _validate_transition(current: StrEnum | str, target: StrEnum | str, transitions: dict) -> None:
    source_type = type(current) if isinstance(current, StrEnum) else None
    if source_type is None:
        raise TypeError("Pass enum values to the transition validator")
    source, destination = source_type(current), source_type(target)
    if destination not in transitions[source]:
        raise ValueError(f"Invalid {source_type.__name__} transition: {source} -> {destination}")


def validate_task_transition(current: TaskState | str, target: TaskState | str) -> None:
    source, destination = TaskState(current), TaskState(target)
    if destination not in TASK_TRANSITIONS[source]:
        raise ValueError(f"Invalid Task transition: {source} -> {destination}")


def validate_stage_transition(current: StageState | str, target: StageState | str) -> None:
    source, destination = StageState(current), StageState(target)
    if destination not in STAGE_TRANSITIONS[source]:
        raise ValueError(f"Invalid Job Stage transition: {source} -> {destination}")
