import pytest

from miniresearch.domain import (
    ArtifactState,
    ComputeJobState,
    StageState,
    TaskState,
    validate_artifact_transition,
    validate_compute_job_transition,
    validate_stage_transition,
    validate_task_transition,
)


def test_lost_can_only_enter_recovery():
    validate_compute_job_transition(ComputeJobState.LOST, ComputeJobState.RECOVERING)
    with pytest.raises(ValueError):
        validate_compute_job_transition(ComputeJobState.LOST, ComputeJobState.QUEUED)


def test_terminal_compute_job_states_cannot_be_reopened():
    for terminal in (ComputeJobState.SUCCEEDED, ComputeJobState.FAILED, ComputeJobState.CANCELLED):
        with pytest.raises(ValueError):
            validate_compute_job_transition(terminal, ComputeJobState.RUNNING)


def test_artifact_publication_requires_publishing_state():
    validate_artifact_transition(ArtifactState.STAGING, ArtifactState.VALIDATING)
    validate_artifact_transition(ArtifactState.VALIDATING, ArtifactState.PUBLISHING)
    validate_artifact_transition(ArtifactState.PUBLISHING, ArtifactState.PUBLISHED)
    with pytest.raises(ValueError):
        validate_artifact_transition(ArtifactState.STAGING, ArtifactState.PUBLISHED)


def test_published_artifact_is_immutable():
    with pytest.raises(ValueError):
        validate_artifact_transition(ArtifactState.PUBLISHED, ArtifactState.STAGING)


def test_queued_work_can_be_cancelled_without_worker_execution():
    validate_task_transition(TaskState.QUEUED, TaskState.CANCELLED)
    validate_stage_transition(StageState.QUEUED, StageState.CANCELLED)
    validate_compute_job_transition(ComputeJobState.QUEUED, ComputeJobState.CANCELLED)


def test_task_and_stage_lifecycle_transitions():
    validate_task_transition(TaskState.CREATED, TaskState.QUEUED)
    validate_task_transition(TaskState.QUEUED, TaskState.RUNNING)
    validate_task_transition(TaskState.RUNNING, TaskState.SUCCEEDED)
    validate_stage_transition(StageState.CREATED, StageState.QUEUED)
    validate_stage_transition(StageState.QUEUED, StageState.RUNNING)
    validate_stage_transition(StageState.RUNNING, StageState.RETRY_WAIT)
    with pytest.raises(ValueError):
        validate_task_transition(TaskState.SUCCEEDED, TaskState.RUNNING)
