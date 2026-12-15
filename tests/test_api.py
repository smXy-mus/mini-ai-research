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
