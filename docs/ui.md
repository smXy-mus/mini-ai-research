# Web Panel

The first Web Panel is served from the same FastAPI process at `/`. It uses plain HTML, CSS, and JavaScript with no bundler or external CDN dependency.

## Current functionality
- Overview counts and recent Run activity.
- Project creation and browsing.
- Experiment creation and browsing.
- Run creation with a small JSON configuration (method and seed).
- Queueing a Run through the Control Plane API.
- Event log and HTTP polling refresh.
- Run cancellation controls: queued Runs cancel immediately; running Runs require Worker stop confirmation.
- Responsive layout with a compact mobile navigation bar.

## Important boundaries
This panel is a control-plane UI, not a training engine. Queueing a Run only creates coordination records. There is no Worker subprocess, GPU telemetry, provider adapter, or model training implementation yet. Cancellation is a control protocol only; a real Worker must poll the cancellation endpoint and call stop-confirmed only after its child process exits. Keep the API bound to loopback; authentication and LAN access are not implemented.
