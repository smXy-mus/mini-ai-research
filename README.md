# Mini AI Research

A modular-monolith research platform for managing model experiments, training runs, compute workers, checkpoints, evaluation, and model exports.

## Project status

Architecture baseline: Draft 0.4 with Addenda 0.4.1, 0.4.2, and 0.4.3.

Implementation is developed on feature branches. The `main` branch is reserved as the integration baseline.

## Web Panel

Start the local Control Plane and open `http://127.0.0.1:8000/` in a browser. The responsive panel provides a dashboard, project and experiment navigation, Run creation/queueing, recent activity, and polling-based status refresh. The panel is served by FastAPI and uses the same local API; it does not add a separate frontend build step. Queued Runs can be cancelled immediately; running Runs enter CANCEL_REQUESTED until a Worker confirms the process has stopped. A local Worker lifecycle and an optional local-only SFT + LoRA adapter are implemented. External compute-provider adapters, authentication, and LAN access are not implemented. Keep the service bound to `127.0.0.1`.

## Development

See `docs/` for architecture and development documentation. The current feature branch contains the application foundation, Worker lifecycle, metadata registry, artifact/checkpoint primitives, and the first optional SFT + LoRA adapter. End-to-end training on a real model and target hardware remains unverified.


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

An expired active lease is deliberately not reclaimed automatically. It blocks another claim until an operator uses the explicit reconciliation endpoint below after independently confirming that the previous execution has stopped. The standalone Worker consumes these endpoints; external compute-provider submission and reconciliation adapters are still future work.

## Expired Worker recovery

An expired lease is not proof that its process stopped. The Control Plane intentionally keeps the lease active and blocks another claim. Only after independently verifying that the old process has exited may an operator reconcile it:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/compute-jobs/COMPUTE_JOB_ID/reconcile \
  -H "Content-Type: application/json" \
  -d '{"execution_stopped":true,"reason":"Verified that the local process exited"}'
```

This moves the Compute Job, Task, Stage, and Run into `RECOVERING`, releases the old lease, and preserves the old Compute Job record. The confirmation is an operator assertion, not an automatic process check; do not send it while the old process may still be running.

Queue a new attempt only after reconciliation:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/runs/RUN_ID/retry
```

Retry creates a new Compute Job with the next retry number. It does not reuse or overwrite the previous attempt. The fencing token increases on the next Worker claim, so stale Worker heartbeats and completion reports are rejected. Cancellation races are also handled: if a still-live Worker finishes after a cancellation request, its actual completion outcome is recorded rather than discarded.

## Standalone Worker process

Start the Control Plane first, then start a Worker in a second terminal:

```bash
python -m miniresearch.worker
```

The Worker is a separate OS process. It claims one Compute Job at a time, sends heartbeats, polls cancellation, runs its executor in a child process, and reports completion only after that child exits. On cancellation it requests cooperative shutdown first, then terminates the child after the configured grace period; it confirms cancellation only after the child is no longer running.

Configuration is available through environment variables: `MINIRESEARCH_API_URL`, `MINIRESEARCH_WORKER_ID`, `MINIRESEARCH_LEASE_SECONDS`, and `MINIRESEARCH_LOG_LEVEL`.

**Important:** the default `UnsupportedExecutor` deliberately marks claimed jobs as FAILED with a clear error; it never reports fake training success. The optional SFT + LoRA adapter is enabled only with `MINIRESEARCH_EXECUTOR=sft_lora` and compatible PyTorch/training dependencies. No end-to-end training run has yet been verified on a real model and target machine. Process isolation here is lifecycle management, not a security sandbox.

## Model and Dataset registry (metadata-only slice)

The Control Plane can register model and dataset records, then add immutable versions identified by a required SHA-256 digest. Version rows cannot be updated or deleted. A Run can pin one model version and one dataset version; creation stores a canonical immutable snapshot containing its configuration and the exact version metadata. The snapshot has its own SHA-256 digest and is returned by `GET /api/v1/runs/{run_id}`.

Example model version:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/models \
  -H "Content-Type: application/json" -d '{"name":"TinyLM"}'
curl -X POST http://127.0.0.1:8000/api/v1/models/MODEL_ID/versions \
  -H "Content-Type: application/json" \
  -d '{"version_name":"v1","source_uri":"hf://org/model","sha256":"REPLACE_WITH_64_HEX_SHA256","format":"safetensors","architecture":"decoder-transformer"}'
```

Dataset versions use `POST /api/v1/datasets` and `POST /api/v1/datasets/DATASET_ID/versions` with `version_name`, `source_uri`, `sha256`, `format`, and optional `row_count`.

When creating a Run, pass `model_version_id` and/or `dataset_version_id` alongside `name` and `config`. The IDs must refer to existing immutable versions.

**Scope limit:** this is a metadata registry, not an artifact uploader or validator. It does not download remote URIs, prove that a supplied digest matches a file, or automatically connect registry versions to the content-addressed Artifact Store. Artifact ingestion and the registry-to-store publication workflow remain future work. Treat source URIs as descriptive metadata, not as instructions for the Control Plane to fetch arbitrary URLs.

## Verified artifact upload API

Model and dataset versions can now receive an immutable uploaded artifact. The upload is streamed to a temporary file, checked against the SHA-256 already pinned in the version record, and only then published into the local content-addressed store. A version can be bound once; repeated upload requests leave the existing binding unchanged, and mismatched bytes are rejected before publication.

The default store is `data/artifacts`. Set `MINIRESEARCH_ARTIFACT_DIR` consistently for the Control Plane and any local Worker that will consume the store. The default per-upload limit is 8 GiB; change it with `MINIRESEARCH_MAX_ARTIFACT_BYTES`. Keep the API on `127.0.0.1`; this upload endpoint is not authenticated for network exposure.

PowerShell example (replace the version ID and file path; the version must already be registered with the exact file digest):

```powershell
curl.exe -X PUT "http://127.0.0.1:8000/api/v1/artifacts/dataset/DATASET_VERSION_ID" `
  --data-binary "@C:\Datasets\train.jsonl"
curl.exe "http://127.0.0.1:8000/api/v1/artifacts/dataset/DATASET_VERSION_ID/info"
```

Download a published artifact with `GET /api/v1/artifacts/{model|dataset}/{version_id}`. This slice provides verified storage and immutable registry bindings; automatically resolving uploaded model archives into Transformers directories and routing those objects into the SFT Worker is still a separate integration step.

### Artifact-backed training inputs

The Worker receives artifact references alongside the immutable Run snapshot. The Control Plane and Worker must point to the same local artifact store using `MINIRESEARCH_ARTIFACT_DIR` (default `data/artifacts`). Runs that use `local-upload://` sources or `transformers-zip` model versions cannot be queued until their required artifacts have been published.

- Dataset: upload the exact JSONL bytes; the artifact SHA-256 must equal the dataset version SHA-256.
- Model: register the deterministic directory digest from the extracted Transformers folder and set the version format to `transformers-zip`. ZIP the folder contents with `config.json` at the archive root. Upload the ZIP with `X-Artifact-SHA256` set to the ZIP file digest; the Worker extracts it into a verified cache and checks the extracted directory digest against the model version.
- Model archive extraction rejects traversal paths, links and special files, excessive entry counts, and archives above the configured unpacked-size limit. Defaults: 100,000 entries and 64 GiB unpacked; configure with `MINIRESEARCH_MAX_MODEL_ARCHIVE_ENTRIES` and `MINIRESEARCH_MAX_MODEL_UNPACK_BYTES`.

The archive digest and extracted model-directory digest are deliberately separate values. Do not use the ZIP digest as the model version's directory digest.

## Artifact storage, checkpoints, and SFT + LoRA

The local artifact store publishes files by verified SHA-256 into a content-addressed layout. Publication copies to a staging file, flushes it, verifies the digest, and atomically moves it into the object store. Existing objects are never overwritten.

The Checkpoint Manager distinguishes:
- `MODEL`: final weights/tokenizer for inference or export; not sufficient to resume optimizer state.
- `TRAINING`: a Trainer checkpoint bundle containing model/adapter, optimizer, scheduler, and trainer state where the engine saved them. Resume validates the pinned model and dataset digests, training-config fingerprint, framework versions, and world size before safe extraction.

### Launch a training Run from the Web Panel

The Run dialog now creates and pins a local model version and JSONL dataset version, configures the supported SFT + LoRA parameters, creates the Run snapshot, and queues it. It does not upload model weights through the browser; the Worker reads the local paths on the same PC.

1. Prepare a local Transformers model folder and a UTF-8 JSONL dataset. Each dataset line must be a JSON object with a `text` field, for example:
   ```json
   {"text":"Q: What is a star?\\nA: A star is a luminous sphere of plasma."}
   ```
2. In the activated project virtual environment, calculate the exact digests (replace the paths):
   ```powershell
   python -c "from pathlib import Path; from miniresearch.training import hash_directory; print(hash_directory(Path(r'C:\\Models\\MyModel')))"
   python -c "from pathlib import Path; from miniresearch.training import hash_file; print(hash_file(Path(r'C:\\Datasets\\train.jsonl')))"
   ```
3. In the Web Panel, open Projects, select a project and an experiment, open Runs, and choose **New run**. Enter the two local paths and the matching SHA-256 values, then set the training parameters. The form registers both immutable versions, creates the Run snapshot, and queues it.
4. In a second PowerShell window, activate the same virtual environment and start the Worker with the SFT + LoRA executor:
   ```powershell
   $env:MINIRESEARCH_EXECUTOR = "sft_lora"
   $env:MINIRESEARCH_CHECKPOINT_DIR = "data/checkpoints"
   python -m miniresearch.worker
   ```
5. Return to Runs and refresh. The status should move from QUEUED to RUNNING and then SUCCEEDED or FAILED. The Worker terminal contains training errors. Checkpoints are written under the configured checkpoint directory.

The Web Panel exposes the first supported SFT + LoRA configuration, per-Run loss metrics, and checkpoint inventory. Open **Metrics / checkpoints** on a Run to inspect its loss curve and saved states. A real model run still needs to be validated on the target PC; do not assume GPU acceleration until the installed PyTorch build and hardware are checked.

When resuming from a **TRAINING** checkpoint, use **Resume from here**. The panel creates a new Run pinned to the same model and dataset versions and queues it with the selected checkpoint ID. The Worker verifies model, dataset, training configuration, framework versions, and world size before restoring optimizer state. The original and resumed Runs remain separate history records. **MODEL** checkpoints contain weights only and are not resumable training states.

The Worker reports step, epoch, loss, and learning rate through the Control Plane. The Web Panel refreshes the selected Run's metrics on its normal polling cycle. The Control Plane and Worker must use the same `MINIRESEARCH_CHECKPOINT_DIR`; when unset, both use `data/checkpoints`.

### Optional SFT + LoRA engine

PyTorch wheels depend on OS, Python version, and CPU/GPU/CUDA choice. Install a matching PyTorch build first using the official PyTorch installation selector, then install the project extra:

```powershell
# In the activated project virtual environment, after installing suitable PyTorch:
pip install -e ".[training]"

$env:MINIRESEARCH_EXECUTOR = "sft_lora"
$env:MINIRESEARCH_CHECKPOINT_DIR = "data/checkpoints"
python -m miniresearch.worker
```

The Worker remains on the safe `unsupported` executor by default. SFT + LoRA is enabled only by explicitly setting `MINIRESEARCH_EXECUTOR=sft_lora`.

The first adapter is deliberately local-only:
- Model version `source_uri`: local Transformers model directory (or `file://` URI); `format`: `transformers`, `hf-transformers`, or `safetensors`.
- Dataset version `source_uri`: local JSONL file; `format`: `jsonl`.
- The model version SHA-256 is the deterministic directory digest from `miniresearch.training.hash_directory(Path("PATH_TO_MODEL"))`; the dataset digest is `miniresearch.training.hash_file(Path("PATH_TO_DATASET"))`. Print them in PowerShell with:
  ```powershell
  python -c "from pathlib import Path; from miniresearch.training import hash_directory; print(hash_directory(Path(r'C:\\Models\\MyModel')))"
  python -c "from pathlib import Path; from miniresearch.training import hash_file; print(hash_file(Path(r'C:\\Datasets\\train.jsonl')))"
  ```
- Each JSONL row should contain a `text` field, or configure `question_field` and `answer_field` in the Run's `config.training`.
- Training options live in `config.training`: `epochs`, `batch_size`, `gradient_accumulation_steps`, `learning_rate`, `max_seq_length`, `save_steps`, `lora_r`, `lora_alpha`, `lora_dropout`, `target_modules`, and `gradient_checkpointing`.
- To resume, set `config.training.resume_checkpoint_id` to a compatible TRAINING checkpoint ID. Model-only checkpoints are rejected for resume.

No remote model or dataset URI is downloaded. Prepare and verify local files first. The adapter does not yet provide distributed training, provider migration, evaluation, automatic GPU memory tuning, or checkpoint browsing in the Web Panel. The training dependencies are optional and are not installed by the normal Control Plane setup.
