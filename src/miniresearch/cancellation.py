"""Cancellation requests and confirmed-stop handling for Runs and Workers."""
from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from miniresearch.domain import (
    ComputeJobState,
    StageState,
    TaskState,
    validate_compute_job_transition,
    validate_stage_transition,
    validate_task_transition,
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _event(
    connection: sqlite3.Connection,
    entity_type: str,
    entity_id: str,
    event_type: str,
    payload: dict,
    created_at: str,
) -> None:
    connection.execute(
        """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
           VALUES(?,?,?,?,?)""",
        (entity_type, entity_id, event_type, json.dumps(payload, sort_keys=True), created_at),
    )


def request_run_cancellation(connection: sqlite3.Connection, run_id: str) -> dict:
    """Request cancellation; queued work can be cancelled immediately, running work cannot."""
    row = connection.execute(
        """SELECT r.id AS run_id,r.status AS run_status,t.id AS task_id,
                  t.status AS task_status,s.id AS stage_id,s.status AS stage_status,
                  j.id AS job_id,j.status AS job_status
           FROM runs r JOIN tasks t ON t.run_id=r.id
           JOIN job_stages s ON s.task_id=t.id AND s.stage_index=0
           LEFT JOIN compute_jobs j ON j.stage_id=s.id
           WHERE r.id=? ORDER BY j.retry_number DESC LIMIT 1""",
        (run_id,),
    ).fetchone()
    if row is None:
        raise LookupError("Run not found")
    if row["run_status"] in {"SUCCEEDED", "FAILED", "CANCELLED"}:
        raise ValueError(f"Run is already terminal: {row['run_status']}")

    now = _now()
    task_state, stage_state, job_state = (
        row["task_status"], row["stage_status"], row["job_status"]
    )
    if task_state == "CREATED":
        validate_task_transition(TaskState.CREATED, TaskState.CANCELLED)
        validate_stage_transition(StageState.CREATED, StageState.CANCELLED)
        connection.execute("UPDATE tasks SET status='CANCELLED' WHERE id=?", (row["task_id"],))
        connection.execute("UPDATE job_stages SET status='CANCELLED' WHERE id=?", (row["stage_id"],))
        connection.execute("UPDATE runs SET status='CANCELLED' WHERE id=?", (run_id,))
        outcome = "CANCELLED"
    elif job_state == "QUEUED":
        validate_compute_job_transition(ComputeJobState.QUEUED, ComputeJobState.CANCELLED)
        validate_task_transition(TaskState(task_state), TaskState.CANCELLED)
        validate_stage_transition(StageState(stage_state), StageState.CANCELLED)
        connection.execute("UPDATE compute_jobs SET status='CANCELLED' WHERE id=?", (row["job_id"],))
        connection.execute("UPDATE tasks SET status='CANCELLED' WHERE id=?", (row["task_id"],))
        connection.execute("UPDATE job_stages SET status='CANCELLED' WHERE id=?", (row["stage_id"],))
        connection.execute("UPDATE runs SET status='CANCELLED' WHERE id=?", (run_id,))
        outcome = "CANCELLED"
    elif job_state in {"RUNNING", "CANCEL_REQUESTED"}:
        if job_state == "RUNNING":
            validate_compute_job_transition(ComputeJobState.RUNNING, ComputeJobState.CANCEL_REQUESTED)
            connection.execute(
                "UPDATE compute_jobs SET status='CANCEL_REQUESTED' WHERE id=?", (row["job_id"],)
            )
        if task_state == "RUNNING":
            validate_task_transition(TaskState.RUNNING, TaskState.CANCEL_REQUESTED)
            connection.execute(
                "UPDATE tasks SET status='CANCEL_REQUESTED' WHERE id=?", (row["task_id"],)
            )
        if stage_state == "RUNNING":
            validate_stage_transition(StageState.RUNNING, StageState.CANCEL_REQUESTED)
            connection.execute(
                "UPDATE job_stages SET status='CANCEL_REQUESTED' WHERE id=?", (row["stage_id"],)
            )
        connection.execute("UPDATE runs SET status='CANCEL_REQUESTED' WHERE id=?", (run_id,))
        outcome = "CANCEL_REQUESTED"
    else:
        raise ValueError(f"Run cannot be cancelled from state {row['run_status']}")

    _event(connection, "Run", run_id, "RUN_CANCELLATION_REQUESTED",
           {"resulting_status": outcome}, now)
    return {"run_id": run_id, "status": outcome, "compute_job_id": row["job_id"]}


def cancellation_requested(
    connection: sqlite3.Connection,
    compute_job_id: str,
    worker_id: str,
    fencing_token: int,
) -> bool:
    row = connection.execute(
        """SELECT j.status,l.expires_at FROM compute_jobs j
           JOIN worker_leases l ON l.compute_job_id=j.id
           WHERE j.id=? AND l.worker_id=? AND l.fencing_token=? AND l.active=1""",
        (compute_job_id, worker_id, fencing_token),
    ).fetchone()
    if row is None:
        raise PermissionError("Lease is not active or fencing token is stale")
    if datetime.fromisoformat(row["expires_at"]) <= datetime.now(UTC):
        raise PermissionError("Lease has expired; reconciliation is required")
    return row["status"] == "CANCEL_REQUESTED"


def confirm_job_stopped(
    connection: sqlite3.Connection,
    compute_job_id: str,
    worker_id: str,
    fencing_token: int,
) -> None:
    """Mark cancellation only after the Worker has actually stopped its process."""
    row = connection.execute(
        """SELECT j.status,j.stage_id,s.task_id,t.run_id,l.id AS lease_id,l.expires_at
           FROM compute_jobs j JOIN job_stages s ON s.id=j.stage_id
           JOIN tasks t ON t.id=s.task_id
           JOIN worker_leases l ON l.compute_job_id=j.id
           WHERE j.id=? AND l.worker_id=? AND l.fencing_token=? AND l.active=1""",
        (compute_job_id, worker_id, fencing_token),
    ).fetchone()
    if row is None:
        raise PermissionError("Lease is not active or fencing token is stale")
    if datetime.fromisoformat(row["expires_at"]) <= datetime.now(UTC):
        raise PermissionError("Lease has expired; reconciliation is required")
    if row["status"] != "CANCEL_REQUESTED":
        raise ValueError("Cancellation has not been requested for this Compute Job")

    validate_compute_job_transition(
        ComputeJobState.CANCEL_REQUESTED, ComputeJobState.CANCELLED
    )
    validate_stage_transition(StageState.CANCEL_REQUESTED, StageState.CANCELLED)
    validate_task_transition(TaskState.CANCEL_REQUESTED, TaskState.CANCELLED)
    now = _now()
    connection.execute("UPDATE compute_jobs SET status='CANCELLED' WHERE id=?", (compute_job_id,))
    connection.execute("UPDATE job_stages SET status='CANCELLED' WHERE id=?", (row["stage_id"],))
    connection.execute("UPDATE tasks SET status='CANCELLED' WHERE id=?", (row["task_id"],))
    connection.execute("UPDATE runs SET status='CANCELLED' WHERE id=?", (row["run_id"],))
    connection.execute(
        "UPDATE worker_leases SET active=0,released_at=? WHERE id=?", (now, row["lease_id"])
    )
    _event(connection, "ComputeJob", compute_job_id, "JOB_STOP_CONFIRMED",
           {"worker_id": worker_id, "fencing_token": fencing_token}, now)
    _event(connection, "Run", row["run_id"], "RUN_CANCELLED",
           {"compute_job_id": compute_job_id}, now)
