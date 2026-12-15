# Mini AI Research

A modular-monolith research platform for managing model experiments, training runs, compute workers, checkpoints, evaluation, and model exports.

## Project status

Architecture baseline: Draft 0.4 with Addenda 0.4.1, 0.4.2, and 0.4.3.

Implementation is developed on feature branches. The `main` branch is reserved as the integration baseline.

## Web Panel

Start the local Control Plane and open `http://127.0.0.1:8000/` in a browser. The responsive panel provides a dashboard, project and experiment navigation, Run creation/queueing, recent activity, and polling-based status refresh. The panel is served by FastAPI and uses the same local API; it does not add a separate frontend build step. Queued Runs can be cancelled immediately; running Runs enter CANCEL_REQUESTED until a Worker confirms the process has stopped. Compute-provider execution, training processes, authentication, and LAN access are not implemented yet. Keep the service bound to `127.0.0.1`.

## Development

See `docs/` for architecture and development documentation. The first implementation milestone will establish the application foundation and automated checks before adding training execution.


## Queue and claim a Run

After creating a Run, queue it:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/runs/RUN_ID/queue
```

A local Worker can claim one queued Compute Job:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/workers/claim \
  -H "Content-Type: application/json" \
  -d '{"worker_id":"local-worker-1","lease_seconds":60}'
```

The response contains the Compute Job ID and fencing token. The Worker must retain both and send the token with every heartbeat and completion report.

Heartbeat:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/compute-jobs/COMPUTE_JOB_ID/heartbeat \
  -H "Content-Type: application/json" \
  -d '{"worker_id":"local-worker-1","fencing_token":1,"lease_seconds":60}'
```

Report completion only after the actual execution process has stopped:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/compute-jobs/COMPUTE_JOB_ID/complete \
  -H "Content-Type: application/json" \
  -d '{"worker_id":"local-worker-1","fencing_token":1,"outcome":"SUCCEEDED"}'
```

An expired active lease is deliberately not reclaimed automatically. It blocks another claim until a future reconciliation flow can confirm that the previous execution has stopped. These endpoints are a coordination API, not a finished Worker implementation.
