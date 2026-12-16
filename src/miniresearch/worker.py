"""Standalone Worker process for the Mini AI Research Control Plane.

The default executor intentionally refuses jobs: no training engine is registered yet.
A real executor can be injected by a trusted local launcher once an engine adapter exists.
"""
from __future__ import annotations

import json
import inspect
import logging
import multiprocessing
import os
import queue
import signal
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger("miniresearch.worker")


class WorkerAPIError(RuntimeError):
    """Raised when the Control Plane rejects or cannot serve a Worker request."""


class Executor(Protocol):
    """Contract implemented by a trusted training-engine adapter."""

    def execute(
        self,
        job: dict[str, Any],
        cancellation_event: Any,
        report_progress: Callable[..., None] | None = None,
    ) -> str:
        """Execute one job and return SUCCEEDED or FAILED."""


class UnsupportedExecutor:
    """Safe default: fail clearly instead of pretending that training happened."""

    def execute(self, job: dict[str, Any], cancellation_event: Any) -> str:
        config = job.get("config") or {}
        job_type = config.get("job_type", "training")
        raise NotImplementedError(f"No training executor is registered for job type: {job_type}")


class WorkerAPIClient:
    """Small standard-library HTTP client for the local Control Plane."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise WorkerAPIError(f"Control Plane returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise WorkerAPIError(f"Control Plane is unreachable: {exc.reason}") from exc
        if not body:
            return None
        return json.loads(body)

    def claim(self, worker_id: str, lease_seconds: int) -> dict[str, Any] | None:
        return self._post(
            "/api/v1/workers/claim",
            {"worker_id": worker_id, "lease_seconds": lease_seconds},
        )

    def heartbeat(self, job: dict[str, Any], lease_seconds: int) -> None:
        self._post(
            f"/api/v1/compute-jobs/{job['compute_job_id']}/heartbeat",
            {
                "worker_id": job["worker_id"],
                "fencing_token": job["fencing_token"],
                "lease_seconds": lease_seconds,
            },
        )

    def cancellation_requested(self, job: dict[str, Any]) -> bool:
        result = self._post(
            f"/api/v1/compute-jobs/{job['compute_job_id']}/cancellation",
            {"worker_id": job["worker_id"], "fencing_token": job["fencing_token"]},
        )
        return bool(result["cancel_requested"])

    def confirm_stopped(self, job: dict[str, Any]) -> None:
        self._post(
            f"/api/v1/compute-jobs/{job['compute_job_id']}/stop-confirmed",
            {"worker_id": job["worker_id"], "fencing_token": job["fencing_token"]},
        )

    def report_progress(self, job: dict[str, Any], metric: dict[str, Any]) -> None:
        self._post(
            f"/api/v1/compute-jobs/{job['compute_job_id']}/progress",
            {
                "worker_id": job["worker_id"],
                "fencing_token": job["fencing_token"],
                **metric,
            },
        )

    def complete(self, job: dict[str, Any], outcome: str) -> None:
        self._post(
            f"/api/v1/compute-jobs/{job['compute_job_id']}/complete",
            {
                "worker_id": job["worker_id"],
                "fencing_token": job["fencing_token"],
                "outcome": outcome,
            },
        )


def _execute_in_child(
    executor: Executor,
    job: dict[str, Any],
    cancellation_event: Any,
    result_queue: Any,
) -> None:
    try:
        def report_progress(**metric: Any) -> None:
            result_queue.put({"type": "progress", "metric": metric})

        parameters = inspect.signature(executor.execute).parameters
        if len(parameters) >= 3:
            outcome = executor.execute(job, cancellation_event, report_progress)
        else:
            outcome = executor.execute(job, cancellation_event)
        if outcome not in {"SUCCEEDED", "FAILED"}:
            raise ValueError("Executor must return SUCCEEDED or FAILED")
        result_queue.put({"type": "result", "outcome": outcome})
    except (NotImplementedError, ValueError, RuntimeError, OSError) as exc:
        result_queue.put({"type": "result", "outcome": "FAILED", "error": f"{type(exc).__name__}: {exc}"})


class Worker:
    """One-job-at-a-time Worker with heartbeats and confirmed process shutdown."""

    def __init__(
        self,
        api: WorkerAPIClient,
        worker_id: str | None = None,
        executor: Executor | None = None,
        lease_seconds: int = 60,
        heartbeat_interval: float = 15.0,
        cancellation_poll_interval: float = 2.0,
        shutdown_grace_seconds: float = 5.0,
        poll_interval: float = 2.0,
        process_context: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if lease_seconds < 10:
            raise ValueError("lease_seconds must be at least 10")
        if not 0 < heartbeat_interval < lease_seconds:
            raise ValueError("heartbeat_interval must be positive and shorter than the lease")
        if cancellation_poll_interval <= 0 or shutdown_grace_seconds < 0 or poll_interval <= 0:
            raise ValueError("Worker polling and shutdown intervals must be valid")
        self.api = api
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:12]}"
        self.executor = executor or UnsupportedExecutor()
        self.lease_seconds = lease_seconds
        self.heartbeat_interval = heartbeat_interval
        self.cancellation_poll_interval = cancellation_poll_interval
        self.shutdown_grace_seconds = shutdown_grace_seconds
        self.poll_interval = poll_interval
        self.context = process_context or multiprocessing.get_context("spawn")
        self.sleep = sleep

    def run_once(self) -> bool:
        """Claim and process one job. Return False when the queue is empty."""
        job = self.api.claim(self.worker_id, self.lease_seconds)
        if job is None:
            return False
        self._run_claimed_job(job)
        return True

    def _stop_child(self, process: Any, cancellation_event: Any) -> None:
        cancellation_event.set()
        process.join(timeout=self.shutdown_grace_seconds)
        if process.is_alive():
            process.terminate()
            process.join()
        if process.is_alive():
            raise RuntimeError("Worker could not confirm that the executor process stopped")

    def _run_claimed_job(self, job: dict[str, Any]) -> None:
        cancellation_event = self.context.Event()
        result_queue = self.context.Queue()
        process = self.context.Process(
            target=_execute_in_child,
            args=(self.executor, job, cancellation_event, result_queue),
            name=f"miniresearch-job-{job['compute_job_id'][:8]}",
        )
        process.start()
        now = time.monotonic()
        next_heartbeat = now + self.heartbeat_interval
        next_cancellation_poll = now
        cancellation_seen = False
        child_result: dict[str, Any] | None = None

        try:
            while process.is_alive():
                now = time.monotonic()
                if now >= next_heartbeat:
                    self.api.heartbeat(job, self.lease_seconds)
                    next_heartbeat = now + self.heartbeat_interval
                if now >= next_cancellation_poll:
                    cancellation_seen = self.api.cancellation_requested(job)
                    next_cancellation_poll = now + self.cancellation_poll_interval
                    if cancellation_seen:
                        self._stop_child(process, cancellation_event)
                        self.api.confirm_stopped(job)
                        return
                while True:
                    try:
                        message = result_queue.get_nowait()
                    except queue.Empty:
                        break
                    if message.get("type") == "progress":
                        self.api.report_progress(job, message["metric"])
                    elif message.get("type") == "result":
                        child_result = message
                process.join(timeout=0.1)

            process.join()
            # Drain all child messages; metrics are persisted by the Control Plane.
            result = child_result
            while True:
                try:
                    message = result_queue.get_nowait()
                except queue.Empty:
                    break
                if message.get("type") == "progress":
                    self.api.report_progress(job, message["metric"])
                elif message.get("type") == "result":
                    result = message
            # Close the race where cancellation arrived just before the child exited.
            cancellation_seen = self.api.cancellation_requested(job)
            if cancellation_seen:
                self.api.confirm_stopped(job)
                return
            if result is None:
                result = {"outcome": "FAILED", "error": "Executor exited without a result"}
            if result.get("error"):
                logger.error("Compute Job %s failed: %s", job["compute_job_id"], result["error"])
            outcome = result.get("outcome", "FAILED")
            self.api.complete(job, outcome)
        except KeyboardInterrupt:
            self._stop_child(process, cancellation_event)
            if cancellation_seen:
                self.api.confirm_stopped(job)
            raise
        except Exception:
            if process.is_alive():
                self._stop_child(process, cancellation_event)
            raise
        finally:
            if process.is_alive():
                self._stop_child(process, cancellation_event)
            result_queue.close()
            result_queue.join_thread()

    def run_forever(self) -> None:
        logger.info("Worker %s started", self.worker_id)
        while True:
            try:
                claimed = self.run_once()
                if not claimed:
                    self.sleep(self.poll_interval)
            except KeyboardInterrupt:
                logger.info("Worker %s stopping", self.worker_id)
                return
            except Exception:
                logger.exception("Worker %s encountered an error", self.worker_id)
                self.sleep(self.poll_interval)


def _handle_shutdown_signal(signum: int, frame: Any) -> None:
    del signum, frame
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    logging.basicConfig(
        level=os.environ.get("MINIRESEARCH_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    api_url = os.environ.get("MINIRESEARCH_API_URL", "http://127.0.0.1:8000")
    worker_id = os.environ.get("MINIRESEARCH_WORKER_ID")
    lease_seconds = int(os.environ.get("MINIRESEARCH_LEASE_SECONDS", "60"))
    executor_name = os.environ.get("MINIRESEARCH_EXECUTOR", "unsupported").lower()
    if executor_name == "sft_lora":
        from miniresearch.training import SFTLoRAExecutor

        checkpoint_root = Path(os.environ.get("MINIRESEARCH_CHECKPOINT_DIR", "data/checkpoints"))
        executor: Executor = SFTLoRAExecutor(checkpoint_root)
    elif executor_name == "unsupported":
        executor = UnsupportedExecutor()
    else:
        raise ValueError(f"Unknown MINIRESEARCH_EXECUTOR: {executor_name}")

    worker = Worker(
        WorkerAPIClient(api_url),
        worker_id=worker_id,
        executor=executor,
        lease_seconds=lease_seconds,
        heartbeat_interval=min(15.0, max(1.0, lease_seconds / 3)),
    )
    worker.run_forever()


if __name__ == "__main__":
    main()
