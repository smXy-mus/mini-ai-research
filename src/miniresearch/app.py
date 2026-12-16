"""FastAPI application factory for the Mini AI Research Control Plane."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from miniresearch import __version__
from miniresearch.cancellation import cancellation_requested, confirm_job_stopped, request_run_cancellation
from miniresearch.coordination import (
    claim_next_job, complete_job, heartbeat, queue_run,
    reconcile_expired_job, retry_recovered_run,
)
from miniresearch.artifacts import ArtifactRef, ArtifactStore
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
    model_version_id: str | None = None
    dataset_version_id: str | None = None


class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=2000)


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=2000)


class VersionCreate(BaseModel):
    version_name: str = Field(min_length=1, max_length=120)
    source_uri: str = Field(min_length=1, max_length=2048)
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    format: str = Field(min_length=1, max_length=80)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelVersionCreate(VersionCreate):
    architecture: str = Field(default="", max_length=120)


class DatasetVersionCreate(VersionCreate):
    row_count: int | None = Field(default=None, ge=0)


class WorkerClaim(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    lease_seconds: int = Field(default=60, ge=10, le=3600)


class WorkerHeartbeat(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    fencing_token: int = Field(ge=1)
    lease_seconds: int = Field(default=60, ge=10, le=3600)


class WorkerProgress(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    fencing_token: int = Field(ge=1)
    step: int = Field(ge=0)
    epoch: float | None = Field(default=None, ge=0)
    loss: float | None = None
    learning_rate: float | None = Field(default=None, ge=0)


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

    @app.post("/api/v1/models", status_code=status.HTTP_201_CREATED)
    def create_model(payload: ModelCreate) -> dict[str, Any]:
        model_id, created_at = new_id(), utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            connection.execute(
                "INSERT INTO model_records(id,name,description,created_at) VALUES(?,?,?,?)",
                (model_id, payload.name, payload.description, created_at),
            )
            connection.execute(
                """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                   VALUES(?,?,?,?,?)""",
                ("Model", model_id, "MODEL_CREATED",
                 json.dumps({"name": payload.name}), created_at),
            )
        return {"id": model_id, "name": payload.name,
                "description": payload.description, "created_at": created_at}

    @app.get("/api/v1/models")
    def list_models() -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            rows = connection.execute(
                "SELECT id,name,description,created_at FROM model_records ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    @app.post("/api/v1/models/{model_id}/versions", status_code=status.HTTP_201_CREATED)
    def create_model_version(model_id: str, payload: ModelVersionCreate) -> dict[str, Any]:
        version_id, created_at = new_id(), utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            if connection.execute("SELECT 1 FROM model_records WHERE id=?", (model_id,)).fetchone() is None:
                raise HTTPException(status_code=404, detail="Model not found")
            try:
                connection.execute(
                    """INSERT INTO model_versions
                       (id,model_id,version_name,source_uri,sha256,format,architecture,metadata_json,created_at)
                       VALUES(?,?,?,?,?,?,?,?,?)""",
                    (version_id, model_id, payload.version_name, payload.source_uri,
                     payload.sha256.lower(), payload.format, payload.architecture,
                     json.dumps(payload.metadata, sort_keys=True), created_at),
                )
            except Exception as exc:
                if "UNIQUE constraint failed" in str(exc):
                    raise HTTPException(status_code=409, detail="Model version name or checksum already exists") from exc
                raise
            connection.execute(
                """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                   VALUES(?,?,?,?,?)""",
                ("ModelVersion", version_id, "MODEL_VERSION_CREATED",
                 json.dumps({"model_id": model_id, "version_name": payload.version_name,
                             "sha256": payload.sha256.lower()}), created_at),
            )
            row = connection.execute("SELECT * FROM model_versions WHERE id=?", (version_id,)).fetchone()
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result

    @app.get("/api/v1/models/{model_id}/versions")
    def list_model_versions(model_id: str) -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            if connection.execute("SELECT 1 FROM model_records WHERE id=?", (model_id,)).fetchone() is None:
                raise HTTPException(status_code=404, detail="Model not found")
            rows = connection.execute(
                "SELECT * FROM model_versions WHERE model_id=? ORDER BY created_at DESC", (model_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            result.append(item)
        return result

    @app.post("/api/v1/datasets", status_code=status.HTTP_201_CREATED)
    def create_dataset(payload: DatasetCreate) -> dict[str, Any]:
        dataset_id, created_at = new_id(), utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            connection.execute(
                "INSERT INTO dataset_records(id,name,description,created_at) VALUES(?,?,?,?)",
                (dataset_id, payload.name, payload.description, created_at),
            )
            connection.execute(
                """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                   VALUES(?,?,?,?,?)""",
                ("Dataset", dataset_id, "DATASET_CREATED",
                 json.dumps({"name": payload.name}), created_at),
            )
        return {"id": dataset_id, "name": payload.name,
                "description": payload.description, "created_at": created_at}

    @app.get("/api/v1/datasets")
    def list_datasets() -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            rows = connection.execute(
                "SELECT id,name,description,created_at FROM dataset_records ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    @app.post("/api/v1/datasets/{dataset_id}/versions", status_code=status.HTTP_201_CREATED)
    def create_dataset_version(dataset_id: str, payload: DatasetVersionCreate) -> dict[str, Any]:
        version_id, created_at = new_id(), utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            if connection.execute("SELECT 1 FROM dataset_records WHERE id=?", (dataset_id,)).fetchone() is None:
                raise HTTPException(status_code=404, detail="Dataset not found")
            try:
                connection.execute(
                    """INSERT INTO dataset_versions
                       (id,dataset_id,version_name,source_uri,sha256,format,row_count,metadata_json,created_at)
                       VALUES(?,?,?,?,?,?,?,?,?)""",
                    (version_id, dataset_id, payload.version_name, payload.source_uri,
                     payload.sha256.lower(), payload.format, payload.row_count,
                     json.dumps(payload.metadata, sort_keys=True), created_at),
                )
            except Exception as exc:
                if "UNIQUE constraint failed" in str(exc):
                    raise HTTPException(status_code=409, detail="Dataset version name or checksum already exists") from exc
                raise
            connection.execute(
                """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                   VALUES(?,?,?,?,?)""",
                ("DatasetVersion", version_id, "DATASET_VERSION_CREATED",
                 json.dumps({"dataset_id": dataset_id, "version_name": payload.version_name,
                             "sha256": payload.sha256.lower()}), created_at),
            )
            row = connection.execute("SELECT * FROM dataset_versions WHERE id=?", (version_id,)).fetchone()
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result

    @app.get("/api/v1/datasets/{dataset_id}/versions")
    def list_dataset_versions(dataset_id: str) -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            if connection.execute("SELECT 1 FROM dataset_records WHERE id=?", (dataset_id,)).fetchone() is None:
                raise HTTPException(status_code=404, detail="Dataset not found")
            rows = connection.execute(
                "SELECT * FROM dataset_versions WHERE dataset_id=? ORDER BY created_at DESC", (dataset_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            result.append(item)
        return result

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
            model_version = None
            dataset_version = None
            if payload.model_version_id:
                model_version = connection.execute(
                    """SELECT mv.*, mr.name AS model_name FROM model_versions mv
                       JOIN model_records mr ON mr.id=mv.model_id WHERE mv.id=?""",
                    (payload.model_version_id,),
                ).fetchone()
                if model_version is None:
                    raise HTTPException(status_code=404, detail="Model version not found")
            if payload.dataset_version_id:
                dataset_version = connection.execute(
                    """SELECT dv.*, dr.name AS dataset_name FROM dataset_versions dv
                       JOIN dataset_records dr ON dr.id=dv.dataset_id WHERE dv.id=?""",
                    (payload.dataset_version_id,),
                ).fetchone()
                if dataset_version is None:
                    raise HTTPException(status_code=404, detail="Dataset version not found")
            snapshot = {
                "schema_version": 1,
                "run": {"name": payload.name, "experiment_id": experiment_id},
                "config": payload.config,
                "model": dict(model_version) if model_version else None,
                "dataset": dict(dataset_version) if dataset_version else None,
            }
            if snapshot["model"]:
                snapshot["model"]["metadata_json"] = json.loads(snapshot["model"].pop("metadata_json"))
                snapshot["model"]["sha256"] = snapshot["model"]["sha256"].lower()
            if snapshot["dataset"]:
                snapshot["dataset"]["metadata_json"] = json.loads(snapshot["dataset"].pop("metadata_json"))
                snapshot["dataset"]["sha256"] = snapshot["dataset"]["sha256"].lower()
            snapshot_json = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
            snapshot_sha256 = hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest()
            connection.execute(
                """INSERT INTO runs(id,experiment_id,name,status,config_json,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (run_id, experiment_id, payload.name, "CREATED",
                 json.dumps(payload.config, sort_keys=True), created_at),
            )
            connection.execute(
                """INSERT INTO run_snapshots(run_id,snapshot_json,snapshot_sha256,created_at)
                   VALUES(?,?,?,?)""",
                (run_id, snapshot_json, snapshot_sha256, created_at),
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
            "snapshot_sha256": snapshot_sha256,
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

    @app.put("/api/v1/artifacts/{kind}/{version_id}")
    async def upload_version_artifact(kind: str, version_id: str, request: Request) -> dict[str, Any]:
        """Stream bytes into the verified object store and immutably bind them to a version."""
        if kind not in {"model", "dataset"}:
            raise HTTPException(status_code=404, detail="Artifact kind must be model or dataset")
        version_table = "model_versions" if kind == "model" else "dataset_versions"
        binding_table = "model_version_artifacts" if kind == "model" else "dataset_version_artifacts"
        id_column = "model_version_id" if kind == "model" else "dataset_version_id"

        with closing(connect(db_path)) as connection:
            version = connection.execute(
                f"SELECT sha256,format FROM {version_table} WHERE id=?", (version_id,)
            ).fetchone()
            if version is None:
                raise HTTPException(status_code=404, detail=f"{kind.title()} version not found")
            existing = connection.execute(
                f"SELECT sha256 FROM {binding_table} WHERE {id_column}=?", (version_id,)
            ).fetchone()
        version_sha256 = version["sha256"].lower()
        requested_artifact_sha256 = request.headers.get("x-artifact-sha256", "").lower()
        if requested_artifact_sha256 and (
            len(requested_artifact_sha256) != 64
            or any(char not in "0123456789abcdef" for char in requested_artifact_sha256)
        ):
            raise HTTPException(status_code=400, detail="X-Artifact-SHA256 must be a 64-character hex digest")
        expected_sha256 = requested_artifact_sha256 or version_sha256
        if kind == "dataset" and expected_sha256 != version_sha256:
            raise HTTPException(status_code=422, detail="Dataset artifact SHA-256 must match its version digest")
        if kind == "model" and expected_sha256 != version_sha256 and version["format"] != "transformers-zip":
            raise HTTPException(status_code=422, detail="Separate archive digest is supported only for transformers-zip models")
        max_bytes = int(os.environ.get("MINIRESEARCH_MAX_ARTIFACT_BYTES", str(8 * 1024**3)))
        if existing is not None:
            if existing["sha256"] != expected_sha256:
                raise HTTPException(status_code=409, detail="Version already has a different immutable artifact")
            repeated_digest = hashlib.sha256()
            repeated_size = 0
            async for chunk in request.stream():
                repeated_size += len(chunk)
                if repeated_size > max_bytes:
                    raise HTTPException(status_code=413, detail="Artifact exceeds configured upload limit")
                repeated_digest.update(chunk)
            if repeated_digest.hexdigest() != expected_sha256:
                raise HTTPException(status_code=409, detail="Published artifact is immutable; uploaded bytes differ")
            return {"status": "already_published", "sha256": expected_sha256}

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > max_bytes:
                    raise HTTPException(status_code=413, detail="Artifact exceeds configured upload limit")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid Content-Length") from exc

        store = ArtifactStore(Path(os.environ.get("MINIRESEARCH_ARTIFACT_DIR", "data/artifacts")))
        incoming = store.root / ".incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        digest = hashlib.sha256()
        size_bytes = 0
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix="upload-", suffix=".part", dir=incoming, delete=False
            ) as stream:
                temporary_path = Path(stream.name)
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    size_bytes += len(chunk)
                    if size_bytes > max_bytes:
                        raise HTTPException(status_code=413, detail="Artifact exceeds configured upload limit")
                    digest.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())

            actual_sha256 = digest.hexdigest()
            if actual_sha256 != expected_sha256:
                raise HTTPException(
                    status_code=422,
                    detail="Uploaded bytes do not match the declared artifact SHA-256",
                )
            reference = store.publish_file(temporary_path, expected_sha256)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        created_at = utc_now()
        with closing(connect(db_path)) as connection, write_transaction(connection):
            current = connection.execute(
                f"SELECT sha256 FROM {binding_table} WHERE {id_column}=?", (version_id,)
            ).fetchone()
            if current is not None:
                if current["sha256"] != reference.sha256:
                    raise HTTPException(status_code=409, detail="Artifact binding was created concurrently")
            else:
                connection.execute(
                    "INSERT OR IGNORE INTO artifact_objects(sha256,size_bytes,storage_path,created_at) VALUES(?,?,?,?)",
                    (reference.sha256, reference.size_bytes, reference.storage_path, created_at),
                )
                connection.execute(
                    f"INSERT INTO {binding_table}({id_column},sha256,created_at) VALUES(?,?,?)",
                    (version_id, reference.sha256, created_at),
                )
                connection.execute(
                    "INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (f"{kind.title()}Version", version_id, "ARTIFACT_PUBLISHED",
                     json.dumps({"sha256": reference.sha256, "size_bytes": reference.size_bytes}), created_at),
                )
        return {
            "status": "published",
            "sha256": reference.sha256,
            "size_bytes": reference.size_bytes,
            "storage_path": reference.storage_path,
        }

    @app.get("/api/v1/artifacts/{kind}/{version_id}/info")
    def get_version_artifact_info(kind: str, version_id: str) -> dict[str, Any]:
        if kind not in {"model", "dataset"}:
            raise HTTPException(status_code=404, detail="Artifact kind must be model or dataset")
        binding_table = "model_version_artifacts" if kind == "model" else "dataset_version_artifacts"
        id_column = "model_version_id" if kind == "model" else "dataset_version_id"
        with closing(connect(db_path)) as connection:
            row = connection.execute(
                f"SELECT ao.sha256,ao.size_bytes,ao.storage_path,ao.created_at "
                f"FROM {binding_table} b JOIN artifact_objects ao ON ao.sha256=b.sha256 "
                f"WHERE b.{id_column}=?",
                (version_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="No artifact is published for this version")
        return dict(row)

    @app.get("/api/v1/artifacts/{kind}/{version_id}")
    def download_version_artifact(kind: str, version_id: str) -> FileResponse:
        info = get_version_artifact_info(kind, version_id)
        store = ArtifactStore(Path(os.environ.get("MINIRESEARCH_ARTIFACT_DIR", "data/artifacts")))
        try:
            path = store.resolve(ArtifactRef(
                sha256=info["sha256"],
                size_bytes=info["size_bytes"],
                storage_path=info["storage_path"],
            ))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="Published artifact failed integrity verification") from exc
        return FileResponse(path, media_type="application/octet-stream", filename=info["sha256"])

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

    @app.post("/api/v1/compute-jobs/{compute_job_id}/progress")
    def worker_progress(compute_job_id: str, payload: WorkerProgress) -> dict[str, Any]:
        import math

        for label, value in (("loss", payload.loss), ("epoch", payload.epoch), ("learning_rate", payload.learning_rate)):
            if value is not None and not math.isfinite(value):
                raise HTTPException(status_code=422, detail=f"{label} must be finite")
        with closing(connect(db_path)) as connection, write_transaction(connection):
            lease = connection.execute(
                """SELECT wl.task_id,wl.worker_id,wl.fencing_token,wl.expires_at,
                          t.run_id,cj.status
                   FROM worker_leases wl
                   JOIN tasks t ON t.id=wl.task_id
                   JOIN compute_jobs cj ON cj.id=wl.compute_job_id
                   WHERE wl.compute_job_id=? AND wl.active=1""",
                (compute_job_id,),
            ).fetchone()
            if lease is None or lease["worker_id"] != payload.worker_id or lease["fencing_token"] != payload.fencing_token:
                raise HTTPException(status_code=409, detail="Worker lease or fencing token is no longer active")
            if lease["expires_at"] <= utc_now() or lease["status"] != "RUNNING":
                raise HTTPException(status_code=409, detail="Worker lease expired or job is not running")
            connection.execute(
                """INSERT INTO training_metrics
                   (run_id,compute_job_id,step,epoch,loss,learning_rate,created_at)
                   VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(compute_job_id,step) DO UPDATE SET
                     epoch=excluded.epoch,loss=excluded.loss,
                     learning_rate=excluded.learning_rate,created_at=excluded.created_at""",
                (lease["run_id"],compute_job_id,payload.step,payload.epoch,payload.loss,payload.learning_rate,utc_now()),
            )
        return {"status":"recorded","run_id":lease["run_id"],"step":payload.step}

    @app.get("/api/v1/runs/{run_id}/checkpoints")
    def run_checkpoints(run_id: str) -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            run_row = connection.execute(
                "SELECT config_json FROM runs WHERE id=?", (run_id,)
            ).fetchone()
        if run_row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        run_config = json.loads(run_row["config_json"])
        inherited_checkpoint = (run_config.get("training") or {}).get("resume_checkpoint_id")
        from miniresearch.checkpoints import CheckpointManager

        root = Path(os.environ.get("MINIRESEARCH_CHECKPOINT_DIR", "data/checkpoints"))
        manager = CheckpointManager(root)
        items: list[dict[str, Any]] = []
        for manifest_path in manager.manifests.glob("*.json"):
            if manifest_path.is_symlink() or not manifest_path.is_file():
                continue
            try:
                manifest = manager.read(manifest_path.stem)
            except (OSError, ValueError, TypeError):
                continue
            if manifest.compatibility.get("run_id") != run_id and manifest.checkpoint_id != inherited_checkpoint:
                continue
            items.append({
                "checkpoint_id": manifest.checkpoint_id,
                "checkpoint_type": manifest.checkpoint_type,
                "step": manifest.step,
                "created_at": manifest.created_at,
                "resumable": manifest.checkpoint_type == "TRAINING",
            })
        return sorted(items, key=lambda item: (item["step"], item["created_at"]))

    @app.get("/api/v1/runs/{run_id}/metrics")
    def run_metrics(run_id: str, limit: int = 500) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 2000))
        with closing(connect(db_path)) as connection:
            exists = connection.execute("SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone()
            if exists is None:
                raise HTTPException(status_code=404, detail="Run not found")
            rows = connection.execute(
                """SELECT step,epoch,loss,learning_rate,created_at
                   FROM training_metrics WHERE run_id=?
                   ORDER BY step DESC LIMIT ?""",
                (run_id,safe_limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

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
        with closing(connect(db_path)) as connection:
            snapshot = connection.execute(
                "SELECT snapshot_json,snapshot_sha256 FROM run_snapshots WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if snapshot is not None:
            result["snapshot"] = json.loads(snapshot["snapshot_json"])
            result["snapshot_sha256"] = snapshot["snapshot_sha256"]
        return result

    return app


app = create_app()
