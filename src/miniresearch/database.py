"""SQLite persistence for the local Control Plane."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS projects (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
 id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id), name TEXT NOT NULL,
 description TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiments_project ON experiments(project_id);
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id), name TEXT NOT NULL,
 status TEXT NOT NULL, config_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);
CREATE TABLE IF NOT EXISTS tasks (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL UNIQUE REFERENCES runs(id), status TEXT NOT NULL, fencing_token INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_stages (
 id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id), stage_index INTEGER NOT NULL,
 stage_type TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE(task_id, stage_index)
);
CREATE TABLE IF NOT EXISTS compute_jobs (
 id TEXT PRIMARY KEY, stage_id TEXT NOT NULL REFERENCES job_stages(id), retry_number INTEGER NOT NULL,
 provider_id TEXT, status TEXT NOT NULL, fencing_token INTEGER NOT NULL DEFAULT 0,
 submission_id TEXT UNIQUE, created_at TEXT NOT NULL, UNIQUE(stage_id, retry_number)
);
CREATE TABLE IF NOT EXISTS worker_leases (
 id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id),
 compute_job_id TEXT NOT NULL REFERENCES compute_jobs(id), worker_id TEXT NOT NULL,
 owner_id TEXT NOT NULL, fencing_token INTEGER NOT NULL, heartbeat_at TEXT NOT NULL,
 expires_at TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
 created_at TEXT NOT NULL, released_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_lease_per_task
 ON worker_leases(task_id) WHERE active=1;
CREATE INDEX IF NOT EXISTS idx_leases_expiry ON worker_leases(active, expires_at);
CREATE TABLE IF NOT EXISTS event_log (
 id INTEGER PRIMARY KEY AUTOINCREMENT, entity_type TEXT NOT NULL, entity_id TEXT NOT NULL,
 event_type TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_entity ON event_log(entity_type, entity_id, id);
CREATE TABLE IF NOT EXISTS training_metrics (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 run_id TEXT NOT NULL REFERENCES runs(id),
 compute_job_id TEXT NOT NULL REFERENCES compute_jobs(id),
 step INTEGER NOT NULL,
 epoch REAL,
 loss REAL,
 learning_rate REAL,
 created_at TEXT NOT NULL,
 UNIQUE(compute_job_id, step)
);
CREATE INDEX IF NOT EXISTS idx_training_metrics_run ON training_metrics(run_id, step);

CREATE TABLE IF NOT EXISTS model_records (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
 created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_versions (
 id TEXT PRIMARY KEY, model_id TEXT NOT NULL REFERENCES model_records(id),
 version_name TEXT NOT NULL, source_uri TEXT NOT NULL, sha256 TEXT NOT NULL,
 format TEXT NOT NULL, architecture TEXT NOT NULL DEFAULT '',
 metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL,
 UNIQUE(model_id, version_name), UNIQUE(model_id, sha256)
);
CREATE INDEX IF NOT EXISTS idx_model_versions_model ON model_versions(model_id, created_at);
CREATE TABLE IF NOT EXISTS dataset_records (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
 created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_versions (
 id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES dataset_records(id),
 version_name TEXT NOT NULL, source_uri TEXT NOT NULL, sha256 TEXT NOT NULL,
 format TEXT NOT NULL, row_count INTEGER, metadata_json TEXT NOT NULL DEFAULT '{}',
 created_at TEXT NOT NULL, UNIQUE(dataset_id, version_name), UNIQUE(dataset_id, sha256)
);
CREATE INDEX IF NOT EXISTS idx_dataset_versions_dataset ON dataset_versions(dataset_id, created_at);
CREATE TABLE IF NOT EXISTS run_snapshots (
 run_id TEXT PRIMARY KEY REFERENCES runs(id),
 snapshot_json TEXT NOT NULL, snapshot_sha256 TEXT NOT NULL,
 created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact_objects (
 sha256 TEXT PRIMARY KEY, size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
 storage_path TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_version_artifacts (
 model_version_id TEXT PRIMARY KEY REFERENCES model_versions(id),
 sha256 TEXT NOT NULL REFERENCES artifact_objects(sha256), created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_version_artifacts (
 dataset_version_id TEXT PRIMARY KEY REFERENCES dataset_versions(id),
 sha256 TEXT NOT NULL REFERENCES artifact_objects(sha256), created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS model_version_artifacts_no_update
 BEFORE UPDATE ON model_version_artifacts BEGIN SELECT RAISE(ABORT, 'artifact bindings are immutable'); END;
CREATE TRIGGER IF NOT EXISTS model_version_artifacts_no_delete
 BEFORE DELETE ON model_version_artifacts BEGIN SELECT RAISE(ABORT, 'artifact bindings are immutable'); END;
CREATE TRIGGER IF NOT EXISTS dataset_version_artifacts_no_update
 BEFORE UPDATE ON dataset_version_artifacts BEGIN SELECT RAISE(ABORT, 'artifact bindings are immutable'); END;
CREATE TRIGGER IF NOT EXISTS dataset_version_artifacts_no_delete
 BEFORE DELETE ON dataset_version_artifacts BEGIN SELECT RAISE(ABORT, 'artifact bindings are immutable'); END;

CREATE TRIGGER IF NOT EXISTS model_versions_no_update
 BEFORE UPDATE ON model_versions BEGIN SELECT RAISE(ABORT, 'model versions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS model_versions_no_delete
 BEFORE DELETE ON model_versions BEGIN SELECT RAISE(ABORT, 'model versions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS dataset_versions_no_update
 BEFORE UPDATE ON dataset_versions BEGIN SELECT RAISE(ABORT, 'dataset versions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS dataset_versions_no_delete
 BEFORE DELETE ON dataset_versions BEGIN SELECT RAISE(ABORT, 'dataset versions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS run_snapshots_no_update
 BEFORE UPDATE ON run_snapshots BEGIN SELECT RAISE(ABORT, 'run snapshots are immutable'); END;
CREATE TRIGGER IF NOT EXISTS run_snapshots_no_delete
 BEFORE DELETE ON run_snapshots BEGIN SELECT RAISE(ABORT, 'run snapshots are immutable'); END;
"""


def connect(database_path: Path) -> sqlite3.Connection:
    """Open a configured SQLite connection."""
    connection = sqlite3.connect(database_path, timeout=15.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 15000")
    return connection


def initialize_database(database_path: Path) -> None:
    """Create the database directory and initialize schema/WAL mode."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(database_path)) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(SCHEMA)
        task_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(tasks)").fetchall()
        }
        if "fencing_token" not in task_columns:
            connection.execute(
                "ALTER TABLE tasks ADD COLUMN fencing_token INTEGER NOT NULL DEFAULT 0"
            )


@contextmanager
def write_transaction(connection: sqlite3.Connection) -> Iterator[None]:
    """Serialize a control-plane write and commit or roll it back atomically."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield
    except Exception:
        connection.rollback()
        raise
    else:
        connection.commit()
