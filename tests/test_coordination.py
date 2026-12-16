from contextlib import closing

from fastapi.testclient import TestClient

from miniresearch.app import create_app
from miniresearch.database import connect, write_transaction


def _create_queued_run(client: TestClient) -> str:
    project = client.post("/api/v1/projects", json={"name": "P"}).json()
    experiment = client.post(
        f"/api/v1/projects/{project['id']}/experiments",
        json={"name": "E"},
    ).json()
    run = client.post(
        f"/api/v1/experiments/{experiment['id']}/runs",
        json={"name": "R", "config": {"method": "sft"}},
    ).json()
    queued = client.post(f"/api/v1/runs/{run['id']}/queue")
    assert queued.status_code == 202
    return run["id"]


def test_worker_claim_heartbeat_and_completion(tmp_path):
    app = create_app(tmp_path / "coordination.sqlite3")
    with TestClient(app) as client:
        run_id = _create_queued_run(client)
        claim_response = client.post(
            "/api/v1/workers/claim",
            json={"worker_id": "worker-test", "lease_seconds": 60},
        )
        assert claim_response.status_code == 200
        claim = claim_response.json()
        assert claim["run_id"] == run_id
        assert claim["fencing_token"] == 1

        stale = client.post(
            f"/api/v1/compute-jobs/{claim['compute_job_id']}/heartbeat",
            json={"worker_id": "worker-test", "fencing_token": 2},
        )
        assert stale.status_code == 409

        heartbeat = client.post(
            f"/api/v1/compute-jobs/{claim['compute_job_id']}/heartbeat",
            json={"worker_id": "worker-test", "fencing_token": 1},
        )
        assert heartbeat.status_code == 200

        completed = client.post(
            f"/api/v1/compute-jobs/{claim['compute_job_id']}/complete",
            json={
                "worker_id": "worker-test",
                "fencing_token": 1,
                "outcome": "SUCCEEDED",
            },
        )
        assert completed.status_code == 200
        assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "SUCCEEDED"
        assert client.post(
            "/api/v1/workers/claim",
            json={"worker_id": "worker-next"},
        ).json() is None


def test_expired_active_lease_blocks_duplicate_claim(tmp_path):
    app = create_app(tmp_path / "expired.sqlite3")
    with TestClient(app) as client:
        _create_queued_run(client)
        claim = client.post(
            "/api/v1/workers/claim",
            json={"worker_id": "worker-old", "lease_seconds": 60},
        ).json()

        with closing(connect(app.state.database_path)) as connection, write_transaction(connection):
            connection.execute(
                "UPDATE worker_leases SET expires_at='2000-01-01T00:00:00+00:00' WHERE id=?",
                (claim["lease_id"],),
            )

        blocked = client.post(
            "/api/v1/workers/claim",
            json={"worker_id": "worker-new", "lease_seconds": 60},
        )
        assert blocked.status_code == 200
        assert blocked.json() is None



def test_expired_job_requires_explicit_stop_confirmation_before_retry(tmp_path):
    app = create_app(tmp_path / "recovery.sqlite3")
    with TestClient(app) as client:
        run_id = _create_queued_run(client)
        claim = client.post(
            "/api/v1/workers/claim",
            json={"worker_id": "worker-lost", "lease_seconds": 60},
        ).json()
        job_id = claim["compute_job_id"]

        premature = client.post(
            f"/api/v1/compute-jobs/{job_id}/reconcile",
            json={"execution_stopped": True, "reason": "Checking guard"},
        )
        assert premature.status_code == 409

        with closing(connect(app.state.database_path)) as connection, write_transaction(connection):
            connection.execute(
                "UPDATE worker_leases SET expires_at='2000-01-01T00:00:00+00:00' WHERE id=?",
                (claim["lease_id"],),
            )

        unconfirmed = client.post(
            f"/api/v1/compute-jobs/{job_id}/reconcile",
            json={"execution_stopped": False, "reason": "Process state unknown"},
        )
        assert unconfirmed.status_code == 409
        assert client.post(f"/api/v1/runs/{run_id}/retry").status_code == 409

        reconciled = client.post(
            f"/api/v1/compute-jobs/{job_id}/reconcile",
            json={"execution_stopped": True, "reason": "Process exit verified locally"},
        )
        assert reconciled.status_code == 200
        assert reconciled.json()["status"] == "RECOVERING"
        assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "RECOVERING"

        retry = client.post(f"/api/v1/runs/{run_id}/retry")
        assert retry.status_code == 202
        retried = retry.json()
        assert retried["retry_number"] == 2
        assert retried["compute_job_id"] != job_id
        assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "QUEUED"

        stale_heartbeat = client.post(
            f"/api/v1/compute-jobs/{job_id}/heartbeat",
            json={"worker_id": "worker-lost", "fencing_token": claim["fencing_token"]},
        )
        assert stale_heartbeat.status_code == 409

        next_claim = client.post(
            "/api/v1/workers/claim", json={"worker_id": "worker-retry"}
        ).json()
        assert next_claim["compute_job_id"] == retried["compute_job_id"]
        assert next_claim["fencing_token"] == claim["fencing_token"] + 1
