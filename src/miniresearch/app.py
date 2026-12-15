"""FastAPI application factory for the Mini AI Research Control Plane."""
from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from miniresearch import __version__
from miniresearch.cancellation import cancellation_requested, confirm_job_stopped, request_run_cancellation
from miniresearch.coordination import (
    claim_next_job, complete_job, heartbeat, queue_run,
    reconcile_expired_job, retry_recovered_run,
)
from miniresearch.database import connect, initialize_database, write_transaction


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)


class RunCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    config: dict[str, Any] = Field(default_factory=dict)


class WorkerClaim(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    lease_seconds: int = Field(default=60, ge=10, le=3600)


class WorkerHeartbeat(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    fencing_token: int = Field(ge=1)
    lease_seconds: int = Field(default=60, ge=10, le=3600)


class WorkerCompletion(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    fencing_token: int = Field(ge=1)
    outcome: Literal["SUCCEEDED", "FAILED"]


class WorkerIdentity(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    fencing_token: int = Field(ge=1)


class RecoveryConfirmation(BaseModel):
    execution_stopped: bool
    reason: str = Field(min_length=1, max_length=1000)


def create_app(database_path: Path | None = None) -> FastAPI:
    """Build an app instance; tests can provide an isolated database path."""
    db_path = database_path or Path(
        os.environ.get("MINIRESEARCH_DATABASE", "data/control-plane.sqlite3")
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        initialize_database(db_path)
        yield

    app = FastAPI(
        title="Mini AI Research",
        version=__version__,
        description="Local-first Control Plane for model research experiments.",
        lifespan=lifespan,
    )
    app.state.database_path = db_path
    static_dir = Path(__file__).parent / "static"

    @app.get("/", include_in_schema=False)
    def web_panel() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/v1/dashboard")
    def dashboard() -> dict[str, Any]:
        with closing(connect(db_path)) as connection:
            counts = {
                "projects": connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0],
                "experiments": connection.execute("SELECT COUNT(*) FROM experiments").fetchone()[0],
                "runs": connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
                "queued_jobs": connection.execute(
                    "SELECT COUNT(*) FROM compute_jobs WHERE status='QUEUED'"
                ).fetchone()[0],
                "running_jobs": connection.execute(
                    "SELECT COUNT(*) FROM compute_jobs WHERE status='RUNNING'"
                ).fetchone()[0],
                "active_workers": connection.execute(
                    "SELECT COUNT(DISTINCT worker_id) FROM worker_leases WHERE active=1"
                ).fetchone()[0],
            }
            recent_rows = connection.execute(
                """SELECT r.id,r.name,r.status,r.created_at,e.name AS experiment_name,
                          p.name AS project_name,t.status AS task_status,
                          (SELECT cj.status FROM compute_jobs cj
                           JOIN job_stages js ON js.id=cj.stage_id
                           WHERE js.task_id=t.id ORDER BY cj.retry_number DESC LIMIT 1)
                           AS compute_job_status
                   FROM runs r JOIN experiments e ON e.id=r.experiment_id
                   JOIN projects p ON p.id=e.project_id
                   JOIN tasks t ON t.run_id=r.id
                   ORDER BY r.created_at DESC LIMIT 8"""
            ).fetchall()
        return {"counts": counts, "recent_runs": [dict(row) for row in recent_rows]}

    @app.get("/api/v1/events")
    def list_events(limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 200))
        with closing(connect(db_path)) as connection:
            rows = connection.execute(
                """SELECT id,entity_type,entity_id,event_type,payload_json,created_at
                   FROM event_log ORDER BY id DESC LIMIT ?""",
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    @app.post("/api/v1/projects", status_code=status.HTTP_201_CREATED)
    def create_project(payload: ProjectCreate) -> dict[str, Any]:
        project_id, created_at = new_id(), utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            connection.execute(
                "INSERT INTO projects(id,name,description,created_at) VALUES(?,?,?,?)",
                (project_id, payload.name, payload.description, created_at),
            )
            connection.execute(
                """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                   VALUES(?,?,?,?,?)""",
                (
                    "Project", project_id, "PROJECT_CREATED",
                    json.dumps({"name": payload.name}), created_at,
                ),
            )
        return {
            "id": project_id, "name": payload.name,
            "description": payload.description, "created_at": created_at,
        }

    @app.get("/api/v1/projects")
    def list_projects() -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            rows = connection.execute(
                "SELECT id,name,description,created_at FROM projects ORDER BY created_at"
            ).fetchall()
        return [dict(row) for row in rows]

    @app.get("/api/v1/projects/{project_id}/experiments")
    def list_experiments(project_id: str) -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            exists = connection.execute(
                "SELECT 1 FROM projects WHERE id=?", (project_id,)
            ).fetchone()
            if exists is None:
                raise HTTPException(status_code=404, detail="Project not found")
            rows = connection.execute(
                """SELECT id,project_id,name,description,created_at
                   FROM experiments WHERE project_id=? ORDER BY created_at DESC""",
                (project_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @app.get("/api/v1/experiments/{experiment_id}/runs")
    def list_runs(experiment_id: str) -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            exists = connection.execute(
                "SELECT 1 FROM experiments WHERE id=?", (experiment_id,)
            ).fetchone()
            if exists is None:
                raise HTTPException(status_code=404, detail="Experiment not found")
            rows = connection.execute(
                """SELECT r.id,r.experiment_id,r.name,r.status,r.config_json,r.created_at,
                          t.status AS task_status,
                          (SELECT cj.status FROM compute_jobs cj
                           JOIN job_stages js ON js.id=cj.stage_id
                           WHERE js.task_id=t.id ORDER BY cj.retry_number DESC LIMIT 1)
                           AS compute_job_status
                   FROM runs r JOIN tasks t ON t.run_id=r.id
                   WHERE r.experiment_id=? ORDER BY r.created_at DESC""",
                (experiment_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["config"] = json.loads(item.pop("config_json"))
            result.append(item)
        return result

    @app.post(
        "/api/v1/projects/{project_id}/experiments",
        status_code=status.HTTP_201_CREATED,
    )
    def create_experiment(project_id: str, payload: ExperimentCreate) -> dict[str, Any]:
        experiment_id, created_at = new_id(), utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            exists = connection.execute(
                "SELECT 1 FROM projects WHERE id=?", (project_id,)
            ).fetchone()
            if exists is None:
                raise HTTPException(status_code=404, detail="Project not found")
            connection.execute(
                """INSERT INTO experiments(id,project_id,name,description,created_at)
                   VALUES(?,?,?,?,?)""",
                (experiment_id, project_id, payload.name, payload.description, created_at),
            )
            connection.execute(
                """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                   VALUES(?,?,?,?,?)""",
                (
                    "Experiment", experiment_id, "EXPERIMENT_CREATED",
                    json.dumps({"project_id": project_id, "name": payload.name}), created_at,
                ),
            )
        return {
            "id": experiment_id, "project_id": project_id, "name": payload.name,
            "description": payload.description, "created_at": created_at,
        }

    @app.post(
        "/api/v1/experiments/{experiment_id}/runs",
        status_code=status.HTTP_201_CREATED,
    )
    def create_run(experiment_id: str, payload: RunCreate) -> dict[str, Any]:
        run_id, task_id, stage_id = new_id(), new_id(), new_id()
        created_at = utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            exists = connection.execute(
                "SELECT 1 FROM experiments WHERE id=?", (experiment_id,)
            ).fetchone()
            if exists is None:
                raise HTTPException(status_code=404, detail="Experiment not found")
            connection.execute(
                """INSERT INTO runs(id,experiment_id,name,status,config_json,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (run_id, experiment_id, payload.name, "CREATED",
                 json.dumps(payload.config, sort_keys=True), created_at),
            )
            connection.execute(
                "INSERT INTO tasks(id,run_id,status,created_at) VALUES(?,?,?,?)",
                (task_id, run_id, "CREATED", created_at),
            )
            connection.execute(
                """INSERT INTO job_stages(id,task_id,stage_index,stage_type,status,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (stage_id, task_id, 0, "TRAINING", "CREATED", created_at),
            )
            events = (
                ("Run", run_id, "RUN_CREATED", {"experiment_id": experiment_id}),
                ("Task", task_id, "TASK_CREATED", {"run_id": run_id}),
                ("JobStage", stage_id, "STAGE_CREATED", {"task_id": task_id}),
            )
            for entity_type, entity_id, event_type, event_payload in events:
                connection.execute(
                    """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                       VALUES(?,?,?,?,?)""",
                    (entity_type, entity_id, event_type, json.dumps(event_payload), created_at),
                )
        return {
            "id": run_id, "experiment_id": experiment_id, "name": payload.name,
            "status": "CREATED", "config": payload.config,
            "task_id": task_id, "stage_id": stage_id, "created_at": created_at,
        }

    @app.post("/api/v1/runs/{run_id}/queue", status_code=status.HTTP_202_ACCEPTED)
    def enqueue_run(run_id: str) -> dict[str, Any]:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            try:
                result = queue_run(connection, run_id)
            except LookupError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return result

    @app.post("/api/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> dict[str, Any]:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            try:
                result = request_run_cancellation(connection, run_id)
            except LookupError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return result

    @app.post("/api/v1/workers/claim")
    def worker_claim(payload: WorkerClaim) -> dict[str, Any] | None:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            return claim_next_job(connection, payload.worker_id, payload.lease_seconds)

    @app.post("/api/v1/compute-jobs/{compute_job_id}/reconcile")
    def reconcile_compute_job(
        compute_job_id: str, payload: RecoveryConfirmation
    ) -> dict[str, str]:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            try:
                result = reconcile_expired_job(
                    connection, compute_job_id, payload.execution_stopped, payload.reason
                )
            except LookupError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return result

    @app.post("/api/v1/runs/{run_id}/retry", status_code=status.HTTP_202_ACCEPTED)
    def retry_run(run_id: str) -> dict[str, Any]:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            try:
                return retry_recovered_run(connection, run_id)
            except LookupError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/compute-jobs/{compute_job_id}/heartbeat")
    def worker_heartbeat(compute_job_id: str, payload: WorkerHeartbeat) -> dict[str, str]:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            try:
                expiry = heartbeat(
                    connection, compute_job_id, payload.worker_id,
                    payload.fencing_token, payload.lease_seconds,
                )
            except (PermissionError, TimeoutError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"lease_expires_at": expiry}

    @app.post("/api/v1/compute-jobs/{compute_job_id}/cancellation")
    def worker_cancellation(
        compute_job_id: str, payload: WorkerIdentity
    ) -> dict[str, bool]:
        with closing(connect(db_path)) as connection:
            try:
                requested = cancellation_requested(
                    connection, compute_job_id, payload.worker_id, payload.fencing_token
                )
            except PermissionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"cancel_requested": requested}

    @app.post("/api/v1/compute-jobs/{compute_job_id}/stop-confirmed")
    def worker_stop_confirmed(
        compute_job_id: str, payload: WorkerIdentity
    ) -> dict[str, str]:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            try:
                confirm_job_stopped(
                    connection, compute_job_id, payload.worker_id, payload.fencing_token
                )
            except (PermissionError, ValueError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "CANCELLED"}

    @app.post("/api/v1/compute-jobs/{compute_job_id}/complete")
    def worker_complete(compute_job_id: str, payload: WorkerCompletion) -> dict[str, str]:
        with closing(connect(db_path)) as connection, write_transaction(connection):
            try:
                complete_job(
                    connection, compute_job_id, payload.worker_id,
                    payload.fencing_token, payload.outcome,
                )
            except (PermissionError, TimeoutError, ValueError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": payload.outcome}

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        with closing(connect(db_path)) as connection:
            row = connection.execute(
                """SELECT r.id,r.experiment_id,r.name,r.status,r.config_json,r.created_at,
                          t.id AS task_id,s.id AS stage_id
                   FROM runs r JOIN tasks t ON t.run_id=r.id
                   JOIN job_stages s ON s.task_id=t.id
                   WHERE r.id=? AND s.stage_index=0""",
                (run_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        result = dict(row)
        result["config"] = json.loads(result.pop("config_json"))
        return result

    return app


app = create_app()
