from __future__ import annotations

import time

from miniresearch.worker import Worker, UnsupportedExecutor


class FakeAPI:
    def __init__(self, job=None, cancel=False):
        self.job = job or {
            "compute_job_id": "job-12345678",
            "worker_id": "worker-test",
            "fencing_token": 1,
            "config": {"job_type": "test"},
        }
        self.cancel = cancel
        self.completed = []
        self.confirmed = []
        self.heartbeats = 0
        self.progress = []

    def claim(self, worker_id, lease_seconds):
        return self.job

    def heartbeat(self, job, lease_seconds):
        self.heartbeats += 1

    def cancellation_requested(self, job):
        return self.cancel

    def confirm_stopped(self, job):
        self.confirmed.append(job["compute_job_id"])

    def report_progress(self, job, metric):
        self.progress.append((job['compute_job_id'], metric))

    def complete(self, job, outcome):
        self.completed.append((job["compute_job_id"], outcome))


class SuccessfulExecutor:
    def execute(self, job, cancellation_event):
        return "SUCCEEDED"


class WaitForCancellationExecutor:
    def execute(self, job, cancellation_event):
        cancellation_event.wait(timeout=10)
        return "FAILED"


def _worker(api, executor):
    return Worker(
        api,
        worker_id="worker-test",
        executor=executor,
        lease_seconds=10,
        heartbeat_interval=2,
        cancellation_poll_interval=0.05,
        shutdown_grace_seconds=0.5,
        poll_interval=0.01,
    )


def test_empty_queue_does_not_start_a_process():
    api = FakeAPI(job=None)
    api.claim = lambda worker_id, lease_seconds: None
    assert _worker(api, SuccessfulExecutor()).run_once() is False
    assert api.completed == []


def test_successful_executor_reports_only_after_child_exits():
    api = FakeAPI()
    assert _worker(api, SuccessfulExecutor()).run_once() is True
    assert api.completed == [("job-12345678", "SUCCEEDED")]
    assert api.confirmed == []


def test_default_executor_fails_instead_of_faking_training_success():
    api = FakeAPI()
    worker = _worker(api, UnsupportedExecutor())
    assert worker.run_once() is True
    assert api.completed == [("job-12345678", "FAILED")]


def test_cancellation_confirms_stop_only_after_child_exits():
    api = FakeAPI(cancel=True)
    worker = _worker(api, WaitForCancellationExecutor())
    assert worker.run_once() is True
    assert api.confirmed == ["job-12345678"]
    assert api.completed == []



class IgnoresCancellationExecutor:
    def execute(self, job, cancellation_event):
        time.sleep(30)
        return "SUCCEEDED"


def test_unresponsive_executor_is_terminated_before_stop_confirmation():
    api = FakeAPI(cancel=True)
    worker = Worker(
        api,
        worker_id="worker-test",
        executor=IgnoresCancellationExecutor(),
        lease_seconds=10,
        heartbeat_interval=2,
        cancellation_poll_interval=0.05,
        shutdown_grace_seconds=0.1,
        poll_interval=0.01,
    )
    assert worker.run_once() is True
    assert api.confirmed == ["job-12345678"]
    assert api.completed == []



class SlowSuccessfulExecutor:
    def execute(self, job, cancellation_event):
        time.sleep(0.45)
        return "SUCCEEDED"


def test_worker_renews_lease_while_executor_is_running():
    api = FakeAPI()
    worker = Worker(
        api,
        worker_id="worker-test",
        executor=SlowSuccessfulExecutor(),
        lease_seconds=10,
        heartbeat_interval=0.1,
        cancellation_poll_interval=0.1,
        shutdown_grace_seconds=0.1,
        poll_interval=0.01,
    )
    assert worker.run_once() is True
    assert api.heartbeats >= 1
    assert api.completed == [("job-12345678", "SUCCEEDED")]



class ReportingExecutor:
    def execute(self, job, cancellation_event, report_progress):
        report_progress(step=2, epoch=0.25, loss=1.5, learning_rate=0.0002)
        report_progress(step=4, epoch=0.5, loss=0.9, learning_rate=0.0001)
        return "SUCCEEDED"


def test_worker_forwards_child_progress_before_completion():
    api = FakeAPI()
    assert _worker(api, ReportingExecutor()).run_once() is True
    assert [metric["step"] for _, metric in api.progress] == [2, 4]
    assert api.completed == [("job-12345678", "SUCCEEDED")]
