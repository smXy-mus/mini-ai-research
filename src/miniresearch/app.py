"""FastAPI application factory for the Mini AI Research Control Plane."""
from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from miniresearch import __version__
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


def create_app(database_path: Path | None = None) -> FastAPI:
    """Build an app instance; tests can provide an isolated database path."""
    db_path = database_path or Path(
        os.environ.get("MINIRESEARCH_DATABASE", "data/control-plane.sqlite3")
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Iterator[None]:
        initialize_database(db_path)
        yield

    app = FastAPI(
        title="Mini AI Research",
        version=__version__,
        description="Local-first Control Plane for model research experiments.",
        lifespan=lifespan,
    )
    app.state.database_path = db_path

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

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
                    "Project",
                    project_id,
                    "PROJECT_CREATED",
                    json.dumps({"name": payload.name}),
                    created_at,
                ),
            )
        return {
            "id": project_id,
            "name": payload.name,
            "description": payload.description,
            "created_at": created_at,
        }

    @app.get("/api/v1/projects")
    def list_projects() -> list[dict[str, Any]]:
        with closing(connect(db_path)) as connection:
            rows = connection.execute(
                "SELECT id,name,description,created_at FROM projects ORDER BY created_at"
            ).fetchall()
        return [dict(row) for row in rows]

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
                    "Experiment",
                    experiment_id,
                    "EXPERIMENT_CREATED",
                    json.dumps({"project_id": project_id, "name": payload.name}),
                    created_at,
                ),
            )
        return {
            "id": experiment_id,
            "project_id": project_id,
            "name": payload.name,
            "description": payload.description,
            "created_at": created_at,
        }

    @app.post(
        "/api/v1/experiments/{experiment_id}/runs",
        status_code=status.HTTP_201_CREATED,
    )
    def create_run(experiment_id: str, payload: RunCreate) -> dict[str, Any]:
        run_id, task_id, stage_id = new_id(), new_id(), new_id()
        created_at = utc_now()
        config_json = json.dumps(payload.config, sort_keys=True)
        with closing(connect(db_path)) as connection, write_transaction(connection):
            exists = connection.execute(
                "SELECT 1 FROM experiments WHERE id=?", (experiment_id,)
            ).fetchone()
            if exists is None:
                raise HTTPException(status_code=404, detail="Experiment not found")
            connection.execute(
                """INSERT INTO runs(id,experiment_id,name,status,config_json,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (run_id, experiment_id, payload.name, "CREATED", config_json, created_at),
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
                (
                    "JobStage",
                    stage_id,
                    "STAGE_CREATED",
                    {"task_id": task_id, "stage_type": "TRAINING"},
                ),
            )
            for entity_type, entity_id, event_type, event_payload in events:
                connection.execute(
                    """INSERT INTO event_log(entity_type,entity_id,event_type,payload_json,created_at)
                       VALUES(?,?,?,?,?)""",
                    (entity_type, entity_id, event_type, json.dumps(event_payload), created_at),
                )
        return {
            "id": run_id,
            "experiment_id": experiment_id,
            "name": payload.name,
            "status": "CREATED",
            "config": payload.config,
            "task_id": task_id,
            "stage_id": stage_id,
            "created_at": created_at,
        }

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
