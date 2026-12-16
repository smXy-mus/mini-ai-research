# Mini AI Research — Implementation Baseline

This document translates the approved architecture direction into the first implementation boundary. It does not replace Draft 0.4 or Addenda 0.4.1–0.4.3.

## Architecture shape

- Modular monolith.
- One local Control Plane.
- Separate Worker processes for execution; training does not run inside API request handlers.
- SQLite is the source of truth for control-plane state.
- Filesystem storage holds datasets, checkpoints, model artifacts, and exports.
- Compute providers are accessed through adapters; provider-specific code must not leak into domain rules.
- Web Panel talks to the API and is not a compute node. A PS4 browser is a control surface only.

## First vertical slice

1. FastAPI application factory and health endpoint.
2. SQLite schema for Project, Experiment, Run, Task, Job Stage, Compute Job, and Event Log.
3. Atomic database transactions for entity creation and matching event-log entries.
4. Initial API flow: create Project → create Experiment → create Run.
5. One initial Task and TRAINING Job Stage per Run.
6. Domain transition guards for Compute Job and Artifact lifecycle.
7. Automated tests and CI checks.

No training process or cloud provider is started by this milestone.

## Required invariants

- A Run captures its configuration as JSON at creation time.
- Each Run has one primary Task in this first version.
- Each Task has ordered Job Stages.
- Each retry is a new Compute Job; an existing attempt is not recycled.
- LOST means execution state is unknown; it is not equivalent to FAILED or CANCELLED.
- PUBLISHED artifacts are immutable; updates require a new version.
- State changes and their event-log entries share a SQLite transaction.
- Workers must never write Control Plane tables directly.
- A fencing token is useful only at boundaries that verify it.
- Process separation is not a security sandbox.

## Explicitly not implemented yet

- Worker lease acquisition, heartbeat, fencing-token enforcement, and process supervision.
- Provider adapters, submission reconciliation, and remote cancellation.
- Artifact staging, validation, durable publication, fsync, and crash reconciliation.
- Checkpoint creation and Strict/State/Weights-Only resume.
- Dataset and model registries, training engines, evaluation, and export.
- Authentication and LAN Access. The API must remain loopback-only until a separately reviewed access-control implementation exists.
- Web Panel and PS4 browser validation.

## Local API security boundary

Run the development server bound to 127.0.0.1. Do not bind to 0.0.0.0 or expose the port to a network. LAN Access is intentionally absent from this milestone.
