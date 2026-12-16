# Development Roadmap

Implementation is incremental. Each milestone must have tests and a reviewable diff before the next major subsystem is added.

## Milestone 0 — Repository and Control Plane foundation

- [x] Python package and dependency metadata
- [x] SQLite control-plane schema
- [x] Project / Experiment / Run creation flow
- [x] Task and Job Stage creation for a Run
- [x] Event Log writes in the same transaction
- [x] Lifecycle transition guards
- [x] Unit and API tests
- [x] CI workflow

## Milestone 1 — State transitions and task coordination

- [x] Formal state machines for Task, Stage, and Compute Job
- [x] Transactional task claim and Worker lease
- [x] Monotonic fencing token validation
- [x] Heartbeat and lease expiry
- [x] Cancellation request versus confirmed stop
- [x] Explicit operator-confirmed restart reconciliation; automatic process-state detection remains out of scope

## Milestone 2 — Worker process

- [x] Worker process lifecycle and child-process result IPC
- [ ] CPU/RAM/disk limits and configurable concurrency
- [x] Executor interface decoupled from the Worker lifecycle
- [x] Child-process supervision, cooperative cancellation, and forced termination after a grace period

## Milestone 3 — Compute Provider adapters

- [ ] Provider capability declaration and environment inspection
- [ ] Local provider
- [ ] Notebook provider investigation and adapter
- [ ] Persistent submission ID and idempotency/reconciliation policy
- [ ] Safe provider migration

## Milestone 4 — Artifact and checkpoint foundation

- [x] Local staging area and content-addressed artifact publication
- [x] SHA-256 verification before atomic publication
- [x] Artifact registry rows and immutable model/dataset version bindings
- [ ] Quarantine workflow and PUBLISHING crash reconciliation
- [x] Durable local file publication with platform-aware directory fsync
- [x] Separate MODEL and TRAINING checkpoint types
- [x] Training checkpoint compatibility checks and safe local restore

## Milestone 5 — Training and evaluation

- [x] Dataset and model metadata registries with immutable, SHA-256-addressed versions
- [x] Immutable Run configuration snapshots pinning exact model/dataset versions
- [x] Artifact-backed JSONL dataset ingestion and Transformers ZIP model ingestion with digest validation
- [x] Initial local-only Hugging Face SFT + LoRA Training Engine adapter
- [ ] First end-to-end SFT + LoRA experiment on a real model/dataset/hardware target
- [ ] Evaluation datasets and reports
- [ ] Export and local inference packaging

## Milestone 6 — Web Panel and remote access

- [x] Minimal Web Panel through API only (dashboard, projects, experiments, runs, activity)
- [x] Polling fallback for limited browsers (HTTP polling)
- [ ] Authentication and authorization
- [ ] LAN Access opt-in, HTTPS-first design
- [ ] PS4 browser compatibility testing

## Completion rule

A checkbox is marked complete only after implementation, automated tests, and review of the relevant behavior. A planned feature must never be presented as implemented.
