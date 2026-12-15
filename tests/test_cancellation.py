from fastapi.testclient import TestClient

from miniresearch.app import create_app


def _queued_run(client: TestClient) -> str:
    project = client.post("/api/v1/projects", json={"name": "P"}).json()
    experiment = client.post(
        f"/api/v1/projects/{project['id']}/experiments", json={"name": "E"}
    ).json()
    run = client.post(
        f"/api/v1/experiments/{experiment['id']}/runs",
        json={"name": "R"},
    ).json()
    client.post(f"/api/v1/runs/{run['id']}/queue")
    return run["id"]


def test_queued_run_is_cancelled_immediately(tmp_path):
    with TestClient(create_app(tmp_path / "queued.sqlite3")) as client:
        run_id = _queued_run(client)
        response = client.post(f"/api/v1/runs/{run_id}/cancel")
        assert response.status_code == 200
        assert response.json()["status"] == "CANCELLED"
        assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "CANCELLED"
        assert client.post("/api/v1/workers/claim", json={"worker_id": "w"}).json() is None


def test_running_run_requires_worker_stop_confirmation(tmp_path):
    with TestClient(create_app(tmp_path / "running.sqlite3")) as client:
        run_id = _queued_run(client)
        claim = client.post(
            "/api/v1/workers/claim", json={"worker_id": "worker-a"}
        ).json()
        job_id = claim["compute_job_id"]
        identity = {"worker_id": "worker-a", "fencing_token": claim["fencing_token"]}

        response = client.post(f"/api/v1/runs/{run_id}/cancel")
        assert response.status_code == 200
        assert response.json()["status"] == "CANCEL_REQUESTED"
        assert client.get(
            f"/api/v1/compute-jobs/{job_id}/cancellation", params=identity
        ).status_code == 422  # Worker identity is intentionally a JSON body, not query data.

        poll = client.request(
            "GET", f"/api/v1/compute-jobs/{job_id}/cancellation", json=identity
        )
        assert poll.status_code == 200
        assert poll.json()["cancel_requested"] is True
        assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "CANCEL_REQUESTED"

        stopped = client.post(f"/api/v1/compute-jobs/{job_id}/stop-confirmed", json=identity)
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "CANCELLED"
        assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "CANCELLED"


def test_worker_cannot_confirm_stop_before_cancel_request(tmp_path):
    with TestClient(create_app(tmp_path / "premature.sqlite3")) as client:
        _queued_run(client)
        claim = client.post(
            "/api/v1/workers/claim", json={"worker_id": "worker-a"}
        ).json()
        response = client.post(
            f"/api/v1/compute-jobs/{claim['compute_job_id']}/stop-confirmed",
            json={"worker_id": "worker-a", "fencing_token": claim["fencing_token"]},
        )
        assert response.status_code == 409
