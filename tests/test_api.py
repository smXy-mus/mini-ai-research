from fastapi.testclient import TestClient

from miniresearch.app import create_app


def test_project_experiment_run_flow(tmp_path):
    app = create_app(tmp_path / "test.sqlite3")
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"

        project_response = client.post(
            "/api/v1/projects",
            json={"name": "Research", "description": "First project"},
        )
        assert project_response.status_code == 201
        project = project_response.json()

        experiment_response = client.post(
            f"/api/v1/projects/{project['id']}/experiments",
            json={"name": "Baseline"},
        )
        assert experiment_response.status_code == 201
        experiment = experiment_response.json()

        run_response = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={"name": "First run", "config": {"method": "sft", "seed": 7}},
        )
        assert run_response.status_code == 201
        run = run_response.json()
        assert run["status"] == "CREATED"
        assert run["config"]["method"] == "sft"
        assert run["task_id"] and run["stage_id"]

        fetched = client.get(f"/api/v1/runs/{run['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["id"] == run["id"]


def test_missing_parent_returns_404(tmp_path):
    app = create_app(tmp_path / "test.sqlite3")
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/projects/not-a-project/experiments",
            json={"name": "Invalid"},
        )
        assert response.status_code == 404


def test_dashboard_and_collection_endpoints(tmp_path):
    app = create_app(tmp_path / "test.sqlite3")
    with TestClient(app) as client:
        project = client.post(
            "/api/v1/projects", json={"name": "Panel project"}
        ).json()
        experiment = client.post(
            f"/api/v1/projects/{project['id']}/experiments",
            json={"name": "Panel experiment"},
        ).json()
        run = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={"name": "Panel run", "config": {"method": "sft"}},
        ).json()

        assert client.get("/").status_code == 200
        assert "Mini AI Research" in client.get("/").text
        dashboard = client.get("/api/v1/dashboard").json()
        assert dashboard["counts"]["projects"] == 1
        assert dashboard["counts"]["experiments"] == 1
        assert dashboard["counts"]["runs"] == 1
        assert dashboard["recent_runs"][0]["id"] == run["id"]
        assert client.get(
            f"/api/v1/projects/{project['id']}/experiments"
        ).json()[0]["id"] == experiment["id"]
        assert client.get(
            f"/api/v1/experiments/{experiment['id']}/runs"
        ).json()[0]["id"] == run["id"]
        assert client.get("/api/v1/events").json()


def test_model_dataset_versions_and_run_snapshot_are_immutable(tmp_path):
    import hashlib
    import sqlite3

    app = create_app(tmp_path / "registry.sqlite3")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "Registry"}).json()
        experiment = client.post(
            f"/api/v1/projects/{project['id']}/experiments",
            json={"name": "Pinned experiment"},
        ).json()

        model = client.post(
            "/api/v1/models", json={"name": "TinyLM", "description": "Test model"}
        ).json()
        dataset = client.post(
            "/api/v1/datasets", json={"name": "Dialogue corpus"}
        ).json()
        model_digest = hashlib.sha256(b"model artifact").hexdigest()
        dataset_digest = hashlib.sha256(b"dataset artifact").hexdigest()

        model_version = client.post(
            f"/api/v1/models/{model['id']}/versions",
            json={
                "version_name": "v1",
                "source_uri": "hf://example/tinylm",
                "sha256": model_digest,
                "format": "safetensors",
                "architecture": "decoder-transformer",
                "metadata": {"parameters": 1000000},
            },
        )
        assert model_version.status_code == 201
        dataset_version = client.post(
            f"/api/v1/datasets/{dataset['id']}/versions",
            json={
                "version_name": "v1",
                "source_uri": "file://datasets/dialogue.jsonl",
                "sha256": dataset_digest,
                "format": "jsonl",
                "row_count": 120,
            },
        )
        assert dataset_version.status_code == 201

        run = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={
                "name": "Pinned run",
                "config": {"method": "sft", "seed": 42},
                "model_version_id": model_version.json()["id"],
                "dataset_version_id": dataset_version.json()["id"],
            },
        )
        assert run.status_code == 201
        snapshot_hash = run.json()["snapshot_sha256"]
        fetched = client.get(f"/api/v1/runs/{run.json()['id']}").json()
        assert fetched["snapshot_sha256"] == snapshot_hash
        assert fetched["snapshot"]["model"]["sha256"] == model_digest
        assert fetched["snapshot"]["dataset"]["sha256"] == dataset_digest
        assert fetched["snapshot"]["config"] == {"method": "sft", "seed": 42}

        duplicate_run = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={
                "name": "Pinned run",
                "config": {"method": "sft", "seed": 42},
                "model_version_id": model_version.json()["id"],
                "dataset_version_id": dataset_version.json()["id"],
            },
        )
        assert duplicate_run.status_code == 201
        assert duplicate_run.json()["snapshot_sha256"] == snapshot_hash

        with sqlite3.connect(app.state.database_path) as connection:
            try:
                connection.execute(
                    "UPDATE model_versions SET version_name='mutated' WHERE id=?",
                    (model_version.json()["id"],),
                )
            except sqlite3.IntegrityError:
                pass
            else:
                raise AssertionError("Model version mutation must be rejected")
            try:
                connection.execute(
                    "DELETE FROM run_snapshots WHERE run_id=?",
                    (run.json()["id"],),
                )
            except sqlite3.IntegrityError:
                pass
            else:
                raise AssertionError("Run snapshot deletion must be rejected")


def test_run_rejects_unknown_model_or_dataset_versions(tmp_path):
    app = create_app(tmp_path / "missing-version.sqlite3")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "P"}).json()
        experiment = client.post(
            f"/api/v1/projects/{project['id']}/experiments", json={"name": "E"}
        ).json()
        response = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={"name": "Invalid", "model_version_id": "missing-version"},
        )
        assert response.status_code == 404


def test_worker_claim_receives_pinned_run_snapshot(tmp_path):
    import hashlib

    app = create_app(tmp_path / "claim-snapshot.sqlite3")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "Worker snapshot"}).json()
        experiment = client.post(
            f"/api/v1/projects/{project['id']}/experiments", json={"name": "Pinned"}
        ).json()
        model = client.post("/api/v1/models", json={"name": "M"}).json()
        dataset = client.post("/api/v1/datasets", json={"name": "D"}).json()
        model_version = client.post(
            f"/api/v1/models/{model['id']}/versions",
            json={
                "version_name": "v1", "source_uri": "file:///model",
                "sha256": hashlib.sha256(b"m").hexdigest(),
                "format": "safetensors",
            },
        ).json()
        dataset_version = client.post(
            f"/api/v1/datasets/{dataset['id']}/versions",
            json={
                "version_name": "v1", "source_uri": "file:///data.jsonl",
                "sha256": hashlib.sha256(b"d").hexdigest(), "format": "jsonl",
            },
        ).json()
        run = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={
                "name": "Run", "config": {"method": "sft_lora"},
                "model_version_id": model_version["id"],
                "dataset_version_id": dataset_version["id"],
            },
        ).json()
        queued = client.post(f"/api/v1/runs/{run['id']}/queue")
        assert queued.status_code == 202
        claim = client.post(
            "/api/v1/workers/claim", json={"worker_id": "snapshot-worker"}
        ).json()
        assert claim["snapshot"]["model"]["id"] == model_version["id"]
        assert claim["snapshot"]["dataset"]["id"] == dataset_version["id"]
        assert claim["snapshot_sha256"] == run["snapshot_sha256"]



def test_web_panel_exposes_only_the_implemented_sft_lora_run_flow(tmp_path):
    app = create_app(tmp_path / "training-panel.sqlite3")
    with TestClient(app) as client:
        html = client.get("/").text
        assert "Configure SFT + LoRA" in html
        assert 'method:"sft_lora"' in html
        assert "model_version_id:modelVersion.id" in html
        assert "dataset_version_id:datasetVersion.id" in html
        assert "target_modules" in html
        assert '<option value="qlora">' not in html
        assert "Pretraining (planned)" not in html



def test_worker_progress_is_fenced_and_run_metrics_are_readable(tmp_path):
    app = create_app(tmp_path / "metrics.sqlite3")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "Metrics"}).json()
        experiment = client.post(
            f"/api/v1/projects/{project['id']}/experiments", json={"name": "Telemetry"}
        ).json()
        run = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={"name": "Tracked", "config": {"method": "sft_lora"}},
        ).json()
        client.post(f"/api/v1/runs/{run['id']}/queue")
        claim = client.post("/api/v1/workers/claim", json={"worker_id": "metrics-worker"}).json()
        job_id = claim["compute_job_id"]
        identity = {"worker_id": "metrics-worker", "fencing_token": claim["fencing_token"]}

        response = client.post(
            f"/api/v1/compute-jobs/{job_id}/progress",
            json={**identity, "step": 3, "epoch": 0.5, "loss": 1.25, "learning_rate": 0.0002},
        )
        assert response.status_code == 200
        metrics = client.get(f"/api/v1/runs/{run['id']}/metrics").json()
        assert metrics == [{
            "step": 3, "epoch": 0.5, "loss": 1.25, "learning_rate": 0.0002,
            "created_at": metrics[0]["created_at"],
        }]

        stale = client.post(
            f"/api/v1/compute-jobs/{job_id}/progress",
            json={**identity, "fencing_token": claim["fencing_token"] + 1, "step": 4, "loss": 1.0},
        )
        assert stale.status_code == 409
        assert len(client.get(f"/api/v1/runs/{run['id']}/metrics").json()) == 1


def test_run_checkpoint_inventory_filters_by_run_id(tmp_path, monkeypatch):
    from miniresearch.checkpoints import CheckpointManager

    root = tmp_path / "checkpoints"
    monkeypatch.setenv("MINIRESEARCH_CHECKPOINT_DIR", str(root))
    manager = CheckpointManager(root)
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "trainer_state.json").write_text("{}", encoding="utf-8")

    app = create_app(tmp_path / "checkpoints.sqlite3")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "Checkpoints"}).json()
        experiment = client.post(
            f"/api/v1/projects/{project['id']}/experiments", json={"name": "List"}
        ).json()
        run = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={"name": "Target", "config": {}},
        ).json()
        manifest = manager.create(
            source, "TRAINING", 12, {"run_id": run["id"], "model_sha256": "abc"}
        )
        manager.create(
            source, "TRAINING", 13, {"run_id": "another-run", "model_sha256": "abc"}
        )
        response = client.get(f"/api/v1/runs/{run['id']}/checkpoints")
        assert response.status_code == 200
        assert response.json() == [{
            "checkpoint_id": manifest.checkpoint_id,
            "checkpoint_type": "TRAINING",
            "step": 12,
            "created_at": manifest.created_at,
            "resumable": True,
        }]
        resumed = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={
                "name": "Resume",
                "config": {"training": {"resume_checkpoint_id": manifest.checkpoint_id}},
            },
        ).json()
        inherited = client.get(f"/api/v1/runs/{resumed['id']}/checkpoints").json()
        assert [item["checkpoint_id"] for item in inherited] == [manifest.checkpoint_id]
        assert client.get("/api/v1/runs/not-a-run/checkpoints").status_code == 404



def test_web_panel_exposes_metrics_and_checkpoint_resume_controls(tmp_path):
    app = create_app(tmp_path / "run-monitor.sqlite3")
    with TestClient(app) as client:
        html = client.get("/").text
        assert 'data-monitor="' in html
        assert "/metrics" in html
        assert "/checkpoints" in html
        assert "resumeFromCheckpoint" in html
        assert "Loss history reported by the Worker" in html
        assert "Resume from here" in html



def test_model_version_accepts_only_verified_immutable_artifact_uploads(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setenv("MINIRESEARCH_ARTIFACT_DIR", str(tmp_path / "artifact-store"))
    app = create_app(tmp_path / "artifact-bindings.sqlite3")
    model_bytes = b"verified model weights"
    model_digest = hashlib.sha256(model_bytes).hexdigest()

    with TestClient(app) as client:
        model = client.post("/api/v1/models", json={"name": "Upload model"}).json()
        version = client.post(
            f"/api/v1/models/{model['id']}/versions",
            json={
                "version_name": "v1",
                "source_uri": "local-upload://model",
                "sha256": model_digest,
                "format": "safetensors",
            },
        ).json()

        mismatch = client.put(
            f"/api/v1/artifacts/model/{version['id']}",
            content=b"tampered model",
        )
        assert mismatch.status_code == 422
        assert client.get(f"/api/v1/artifacts/model/{version['id']}/info").status_code == 404

        uploaded = client.put(
            f"/api/v1/artifacts/model/{version['id']}",
            content=model_bytes,
        )
        assert uploaded.status_code == 200
        assert uploaded.json()["status"] == "published"
        assert uploaded.json()["sha256"] == model_digest

        info = client.get(f"/api/v1/artifacts/model/{version['id']}/info")
        assert info.status_code == 200
        assert info.json()["size_bytes"] == len(model_bytes)
        downloaded = client.get(f"/api/v1/artifacts/model/{version['id']}")
        assert downloaded.content == model_bytes

        repeated = client.put(
            f"/api/v1/artifacts/model/{version['id']}",
            content=model_bytes,
        )
        assert repeated.json()["status"] == "already_published"

        replacement = client.put(
            f"/api/v1/artifacts/model/{version['id']}",
            content=b"replacement bytes are not allowed",
        )
        assert replacement.status_code == 409



def test_artifact_uploads_are_attached_to_worker_claim_snapshot(tmp_path, monkeypatch):
    import hashlib
    import zipfile

    monkeypatch.setenv("MINIRESEARCH_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    app = create_app(tmp_path / "artifact-claim.sqlite3")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"tiny"}', encoding="utf-8")
    (model_dir / "weights.safetensors").write_bytes(b"tiny weights")
    from miniresearch.training import hash_directory

    model_directory_digest = hash_directory(model_dir)
    model_archive = tmp_path / "model.zip"
    with zipfile.ZipFile(model_archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in model_dir.iterdir():
            zipped.write(path, path.name)
    model_archive_bytes = model_archive.read_bytes()
    model_archive_digest = hashlib.sha256(model_archive_bytes).hexdigest()

    dataset_bytes = b'{"text":"hello"}\n'
    dataset_digest = hashlib.sha256(dataset_bytes).hexdigest()

    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "Artifact project"}).json()
        experiment = client.post(
            f"/api/v1/projects/{project['id']}/experiments",
            json={"name": "Artifact experiment"},
        ).json()
        model = client.post("/api/v1/models", json={"name": "Packaged model"}).json()
        dataset = client.post("/api/v1/datasets", json={"name": "Uploaded data"}).json()
        model_version = client.post(
            f"/api/v1/models/{model['id']}/versions",
            json={
                "version_name": "v1",
                "source_uri": "local-upload://model.zip",
                "sha256": model_directory_digest,
                "format": "transformers-zip",
            },
        ).json()
        dataset_version = client.post(
            f"/api/v1/datasets/{dataset['id']}/versions",
            json={
                "version_name": "v1",
                "source_uri": "local-upload://train.jsonl",
                "sha256": dataset_digest,
                "format": "jsonl",
            },
        ).json()

        run = client.post(
            f"/api/v1/experiments/{experiment['id']}/runs",
            json={
                "name": "Artifact-backed run",
                "config": {"method": "sft_lora"},
                "model_version_id": model_version["id"],
                "dataset_version_id": dataset_version["id"],
            },
        ).json()
        not_ready = client.post(f"/api/v1/runs/{run['id']}/queue")
        assert not_ready.status_code == 409
        assert "artifact must be published" in not_ready.json()["detail"].lower()

        model_upload = client.put(
            f"/api/v1/artifacts/model/{model_version['id']}",
            content=model_archive_bytes,
            headers={"X-Artifact-SHA256": model_archive_digest},
        )
        assert model_upload.status_code == 200, model_upload.text
        dataset_upload = client.put(
            f"/api/v1/artifacts/dataset/{dataset_version['id']}",
            content=dataset_bytes,
        )
        assert dataset_upload.status_code == 200, dataset_upload.text

        client.post(f"/api/v1/runs/{run['id']}/queue")
        claim = client.post(
            "/api/v1/workers/claim",
            json={"worker_id": "artifact-worker"},
        ).json()
        assert claim["snapshot"]["model"]["artifact"]["sha256"] == model_archive_digest
        assert claim["snapshot"]["model"]["sha256"] == model_directory_digest
        assert claim["snapshot"]["dataset"]["artifact"]["sha256"] == dataset_digest
