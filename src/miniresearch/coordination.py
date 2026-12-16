"""Transactional task claiming, Worker leases, recovery, and fencing-token checks."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta

from miniresearch.domain import (
    ComputeJobState,
    StageState,
    TaskState,
    validate_compute_job_transition,
    validate_stage_transition,
    validate_task_transition,
)


def _now() -> datetime:
    return datetime.now(UTC)


def _stamp(value: datetime) -> str:
    return value.isoformat()


def _event(connection: sqlite3.Connection, entity_type: str, entity_id: str,
           event_type: str, payload: dict, created_at: str) -> None:
    connection.execute(
        """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
           VALUES(?,?,?,?,?)""",
        (entity_type, entity_id, event_type, json.dumps(payload, sort_keys=True), created_at),
    )


def queue_run(connection: sqlite3.Connection, run_id: str) -> dict:
    row = connection.execute(
        """SELECT r.id AS run_id,r.status AS run_status,t.id AS task_id,t.status AS task_status,
                  s.id AS stage_id,s.status AS stage_status
           FROM runs r JOIN tasks t ON t.run_id=r.id
           JOIN job_stages s ON s.task_id=t.id AND s.stage_index=0 WHERE r.id=?""",
        (run_id,),
    ).fetchone()
    if row is None:
        raise LookupError("Run not found")
    snapshot_row = connection.execute(
        "SELECT snapshot_json FROM run_snapshots WHERE run_id=?", (run_id,)
    ).fetchone()
    snapshot = json.loads(snapshot_row["snapshot_json"]) if snapshot_row else {}
    model = snapshot.get("model")
    dataset = snapshot.get("dataset")
    required_artifacts = []
    if model and (
        model.get("format") == "transformers-zip"
        or str(model.get("source_uri", "")).startswith("local-upload://")
    ):
        required_artifacts.append((
            "SELECT 1 FROM model_version_artifacts WHERE model_version_id=?",
            model["id"],
            "Model artifact must be published before queueing this Run",
        ))
    if dataset and str(dataset.get("source_uri", "")).startswith("local-upload://"):
        required_artifacts.append((
            "SELECT 1 FROM dataset_version_artifacts WHERE dataset_version_id=?",
            dataset["id"],
            "Dataset artifact must be published before queueing this Run",
        ))
    for query, version_id, message in required_artifacts:
        if connection.execute(query, (version_id,)).fetchone() is None:
            raise ValueError(message)
    if (row["run_status"], row["task_status"], row["stage_status"]) != (
        "CREATED", "CREATED", "CREATED"
    ):
        raise ValueError("Only a newly created Run can be queued in this version")
    validate_task_transition(TaskState.CREATED, TaskState.QUEUED)
    validate_stage_transition(StageState.CREATED, StageState.QUEUED)
    retry_number = connection.execute(
        "SELECT COALESCE(MAX(retry_number),0)+1 FROM compute_jobs WHERE stage_id=?",
        (row["stage_id"],),
    ).fetchone()[0]
    job_id, created_at = str(uuid.uuid4()), _stamp(_now())
    connection.execute(
        """INSERT INTO compute_jobs(id,stage_id,retry_number,status,created_at)
           VALUES(?,?,?,?,?)""",
        (job_id, row["stage_id"], retry_number, "QUEUED", created_at),
    )
    connection.execute("UPDATE runs SET status='QUEUED' WHERE id=?", (run_id,))
    connection.execute("UPDATE tasks SET status='QUEUED' WHERE id=?", (row["task_id"],))
    connection.execute("UPDATE job_stages SET status='QUEUED' WHERE id=?", (row["stage_id"],))
    _event(connection, "Run", run_id, "RUN_QUEUED", {"compute_job_id": job_id}, created_at)
    _event(connection, "Task", row["task_id"], "TASK_QUEUED", {}, created_at)
    _event(connection, "JobStage", row["stage_id"], "STAGE_QUEUED", {}, created_at)
    _event(connection, "ComputeJob", job_id, "COMPUTE_JOB_QUEUED",
           {"stage_id": row["stage_id"], "retry_number": retry_number}, created_at)
    return {"compute_job_id": job_id, "stage_id": row["stage_id"], "retry_number": retry_number}


def claim_next_job(connection: sqlite3.Connection, worker_id: str, lease_seconds: int) -> dict | None:
    """Claim one queued job. Expired-but-active leases deliberately block new claims."""
    row = connection.execute(
        """SELECT j.id AS compute_job_id,j.stage_id,j.retry_number,t.id AS task_id,
                  r.id AS run_id,r.config_json,r.name AS run_name,
                  rs.snapshot_json,rs.snapshot_sha256
           FROM compute_jobs j JOIN job_stages s ON s.id=j.stage_id
           JOIN tasks t ON t.id=s.task_id JOIN runs r ON r.id=t.run_id
           LEFT JOIN run_snapshots rs ON rs.run_id=r.id
           WHERE j.status='QUEUED' AND NOT EXISTS (
               SELECT 1 FROM worker_leases l WHERE l.task_id=t.id AND l.active=1
           ) ORDER BY j.created_at,j.id LIMIT 1"""
    ).fetchone()
    if row is None:
        return None
    validate_compute_job_transition(ComputeJobState.QUEUED, ComputeJobState.RUNNING)
    validate_task_transition(TaskState.QUEUED, TaskState.RUNNING)
    validate_stage_transition(StageState.QUEUED, StageState.RUNNING)
    token = connection.execute(
        "UPDATE tasks SET fencing_token=fencing_token+1 WHERE id=? RETURNING fencing_token",
        (row["task_id"],),
    ).fetchone()[0]
    now = _now()
    now_text, expires_at, lease_id = (
        _stamp(now), _stamp(now + timedelta(seconds=lease_seconds)), str(uuid.uuid4())
    )
    connection.execute(
        """INSERT INTO worker_leases(
               id,task_id,compute_job_id,worker_id,owner_id,fencing_token,
               heartbeat_at,expires_at,active,created_at
           ) VALUES(?,?,?,?,?,?,?,?,1,?)""",
        (lease_id,row["task_id"],row["compute_job_id"],worker_id,worker_id,
         token,now_text,expires_at,now_text),
    )
    connection.execute("UPDATE compute_jobs SET status='RUNNING',fencing_token=? WHERE id=?",
                       (token,row["compute_job_id"]))
    connection.execute("UPDATE job_stages SET status='RUNNING' WHERE id=?", (row["stage_id"],))
    connection.execute("UPDATE tasks SET status='RUNNING' WHERE id=?", (row["task_id"],))
    connection.execute("UPDATE runs SET status='RUNNING' WHERE id=?", (row["run_id"],))
    _event(connection,"ComputeJob",row["compute_job_id"],"JOB_CLAIMED",
           {"worker_id":worker_id,"fencing_token":token,"lease_id":lease_id},now_text)
    _event(connection,"Task",row["task_id"],"TASK_STARTED",{"worker_id":worker_id},now_text)
    snapshot = json.loads(row["snapshot_json"]) if row["snapshot_json"] else None
    if snapshot:
        model = snapshot.get("model")
        dataset = snapshot.get("dataset")
        if model:
            artifact = connection.execute(
                """SELECT ao.sha256,ao.size_bytes,ao.storage_path
                   FROM model_version_artifacts b JOIN artifact_objects ao ON ao.sha256=b.sha256
                   WHERE b.model_version_id=?""",
                (model["id"],),
            ).fetchone()
            if artifact:
                model["artifact"] = dict(artifact)
        if dataset:
            artifact = connection.execute(
                """SELECT ao.sha256,ao.size_bytes,ao.storage_path
                   FROM dataset_version_artifacts b JOIN artifact_objects ao ON ao.sha256=b.sha256
                   WHERE b.dataset_version_id=?""",
                (dataset["id"],),
            ).fetchone()
            if artifact:
                dataset["artifact"] = dict(artifact)

    return {
        "compute_job_id":row["compute_job_id"],"stage_id":row["stage_id"],
        "task_id":row["task_id"],"run_id":row["run_id"],"run_name":row["run_name"],
        "retry_number":row["retry_number"],"config":json.loads(row["config_json"]),
        "snapshot":snapshot,
        "snapshot_sha256":row["snapshot_sha256"],
        "worker_id":worker_id,"lease_id":lease_id,"fencing_token":token,
        "lease_expires_at":expires_at,
    }


def _active_lease(connection: sqlite3.Connection, compute_job_id: str,
                  worker_id: str, fencing_token: int) -> sqlite3.Row:
    lease = connection.execute(
        """SELECT * FROM worker_leases
           WHERE compute_job_id=? AND worker_id=? AND fencing_token=? AND active=1""",
        (compute_job_id,worker_id,fencing_token),
    ).fetchone()
    if lease is None:
        raise PermissionError("Lease is not active or fencing token is stale")
    if datetime.fromisoformat(lease["expires_at"]) <= _now():
        raise TimeoutError("Lease has expired; reconciliation is required")
    return lease


def heartbeat(connection: sqlite3.Connection, compute_job_id: str, worker_id: str,
              fencing_token: int, lease_seconds: int) -> str:
    lease = _active_lease(connection,compute_job_id,worker_id,fencing_token)
    now = _now()
    now_text, expires_at = _stamp(now), _stamp(now + timedelta(seconds=lease_seconds))
    connection.execute("UPDATE worker_leases SET heartbeat_at=?,expires_at=? WHERE id=?",
                       (now_text,expires_at,lease["id"]))
    _event(connection,"ComputeJob",compute_job_id,"LEASE_HEARTBEAT",
           {"worker_id":worker_id,"fencing_token":fencing_token},now_text)
    return expires_at


def complete_job(connection: sqlite3.Connection, compute_job_id: str, worker_id: str,
                 fencing_token: int, outcome: str) -> None:
    """Accept completion from a live Worker even if cancellation was requested meanwhile."""
    lease = _active_lease(connection,compute_job_id,worker_id,fencing_token)
    if outcome not in {"SUCCEEDED","FAILED"}:
        raise ValueError("Outcome must be SUCCEEDED or FAILED")
    job = connection.execute(
        """SELECT j.status AS job_status,j.stage_id,s.task_id,s.status AS stage_status,
                  t.run_id,t.status AS task_status
           FROM compute_jobs j JOIN job_stages s ON s.id=j.stage_id
           JOIN tasks t ON t.id=s.task_id
           WHERE j.id=? AND j.status IN ('RUNNING','CANCEL_REQUESTED')""",
        (compute_job_id,),
    ).fetchone()
    if job is None:
        raise ValueError("Compute Job is not running")
    validate_compute_job_transition(ComputeJobState(job["job_status"]), ComputeJobState(outcome))
    validate_stage_transition(StageState(job["stage_status"]), StageState(outcome))
    validate_task_transition(TaskState(job["task_status"]), TaskState(outcome))
    now_text = _stamp(_now())
    connection.execute("UPDATE compute_jobs SET status=? WHERE id=?",(outcome,compute_job_id))
    connection.execute("UPDATE job_stages SET status=? WHERE id=?",(outcome,job["stage_id"]))
    connection.execute("UPDATE tasks SET status=? WHERE id=?",(outcome,job["task_id"]))
    connection.execute("UPDATE runs SET status=? WHERE id=?",(outcome,job["run_id"]))
    connection.execute("UPDATE worker_leases SET active=0,released_at=? WHERE id=?",
                       (now_text,lease["id"]))
    _event(connection,"ComputeJob",compute_job_id,"JOB_FINISHED",
           {"outcome":outcome,"worker_id":worker_id,"fencing_token":fencing_token},now_text)
    _event(connection,"JobStage",job["stage_id"],"STAGE_FINISHED",{"outcome":outcome},now_text)
    _event(connection,"Task",job["task_id"],"TASK_FINISHED",{"outcome":outcome},now_text)
    _event(connection,"Run",job["run_id"],"RUN_FINISHED",{"outcome":outcome},now_text)


def reconcile_expired_job(connection: sqlite3.Connection, compute_job_id: str,
                           execution_stopped: bool, reason: str) -> dict:
    """Record operator-confirmed process termination before allowing recovery."""
    if execution_stopped is not True:
        raise ValueError("Explicit confirmation that the old execution stopped is required")
    if not reason.strip():
        raise ValueError("A reconciliation reason is required")
    row = connection.execute(
        """SELECT j.status AS job_status,s.id AS stage_id,s.status AS stage_status,
                  t.id AS task_id,t.status AS task_status,t.run_id,r.status AS run_status,
                  l.id AS lease_id,l.expires_at,l.active
           FROM compute_jobs j JOIN job_stages s ON s.id=j.stage_id
           JOIN tasks t ON t.id=s.task_id JOIN runs r ON r.id=t.run_id
           JOIN worker_leases l ON l.compute_job_id=j.id
           WHERE j.id=? ORDER BY l.created_at DESC LIMIT 1""",
        (compute_job_id,),
    ).fetchone()
    if row is None:
        raise LookupError("Compute Job or its Worker lease was not found")
    if row["job_status"] != "RUNNING":
        raise ValueError("Only an unexpectedly running Compute Job can enter this recovery flow")
    if not row["active"]:
        raise ValueError("Worker lease is already inactive")
    if datetime.fromisoformat(row["expires_at"]) > _now():
        raise ValueError("Worker lease has not expired; do not reconcile a live lease")
    validate_compute_job_transition(ComputeJobState.RUNNING, ComputeJobState.LOST)
    validate_compute_job_transition(ComputeJobState.LOST, ComputeJobState.RECOVERING)
    validate_task_transition(TaskState(row["task_status"]), TaskState.RECOVERING)
    validate_stage_transition(StageState(row["stage_status"]), StageState.RECOVERING)
    if row["run_status"] != "RUNNING":
        raise ValueError("Run state is inconsistent with its running Compute Job")
    now_text = _stamp(_now())
    connection.execute("UPDATE compute_jobs SET status='RECOVERING' WHERE id=?",(compute_job_id,))
    connection.execute("UPDATE tasks SET status='RECOVERING' WHERE id=?",(row["task_id"],))
    connection.execute("UPDATE job_stages SET status='RECOVERING' WHERE id=?",(row["stage_id"],))
    connection.execute("UPDATE runs SET status='RECOVERING' WHERE id=?",(row["run_id"],))
    connection.execute("UPDATE worker_leases SET active=0,released_at=? WHERE id=?",
                       (now_text,row["lease_id"]))
    _event(connection,"ComputeJob",compute_job_id,"JOB_MARKED_LOST",{"reason":reason.strip()},now_text)
    _event(connection,"ComputeJob",compute_job_id,"JOB_RECOVERY_STARTED",
           {"execution_stopped":True},now_text)
    _event(connection,"Task",row["task_id"],"TASK_RECOVERING",{},now_text)
    _event(connection,"JobStage",row["stage_id"],"STAGE_RECOVERING",{},now_text)
    _event(connection,"Run",row["run_id"],"RUN_RECOVERING",{},now_text)
    return {"compute_job_id":compute_job_id,"run_id":row["run_id"],"status":"RECOVERING"}


def retry_recovered_run(connection: sqlite3.Connection, run_id: str) -> dict:
    """Create a new immutable Compute Job attempt after explicit reconciliation."""
    row = connection.execute(
        """SELECT r.id AS run_id,r.status AS run_status,t.id AS task_id,t.status AS task_status,
                  s.id AS stage_id,s.status AS stage_status,j.status AS job_status
           FROM runs r JOIN tasks t ON t.run_id=r.id
           JOIN job_stages s ON s.task_id=t.id AND s.stage_index=0
           JOIN compute_jobs j ON j.stage_id=s.id
           WHERE r.id=? ORDER BY j.retry_number DESC LIMIT 1""",
        (run_id,),
    ).fetchone()
    if row is None:
        raise LookupError("Run or Compute Job not found")
    states = (row["run_status"],row["task_status"],row["stage_status"],row["job_status"])
    if states != ("RECOVERING","RECOVERING","RECOVERING","RECOVERING"):
        raise ValueError("Run must be reconciled and in RECOVERING state before retry")
    if connection.execute(
        "SELECT 1 FROM worker_leases WHERE task_id=? AND active=1",(row["task_id"],)
    ).fetchone():
        raise ValueError("An active Worker lease still exists; retry is blocked")
    validate_task_transition(TaskState.RECOVERING,TaskState.QUEUED)
    validate_stage_transition(StageState.RECOVERING,StageState.RETRY_WAIT)
    validate_stage_transition(StageState.RETRY_WAIT,StageState.QUEUED)
    retry_number = connection.execute(
        "SELECT COALESCE(MAX(retry_number),0)+1 FROM compute_jobs WHERE stage_id=?",
        (row["stage_id"],),
    ).fetchone()[0]
    job_id, now_text = str(uuid.uuid4()), _stamp(_now())
    connection.execute(
        """INSERT INTO compute_jobs(id,stage_id,retry_number,status,created_at)
           VALUES(?,?,?,?,?)""",
        (job_id,row["stage_id"],retry_number,"QUEUED",now_text),
    )
    connection.execute("UPDATE tasks SET status='QUEUED' WHERE id=?",(row["task_id"],))
    connection.execute("UPDATE job_stages SET status='QUEUED' WHERE id=?",(row["stage_id"],))
    connection.execute("UPDATE runs SET status='QUEUED' WHERE id=?",(run_id,))
    _event(connection,"Run",run_id,"RUN_RETRY_QUEUED",
           {"compute_job_id":job_id,"retry_number":retry_number},now_text)
    _event(connection,"Task",row["task_id"],"TASK_REQUEUED",{},now_text)
    _event(connection,"JobStage",row["stage_id"],"STAGE_REQUEUED",{},now_text)
    _event(connection,"ComputeJob",job_id,"COMPUTE_JOB_QUEUED",
           {"stage_id":row["stage_id"],"retry_number":retry_number},now_text)
    return {"compute_job_id":job_id,"stage_id":row["stage_id"],"retry_number":retry_number}
