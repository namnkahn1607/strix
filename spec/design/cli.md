# CLI and Control Daemon

Design rationale for the daemon-and-thin-client model is recorded in [ADR-0001](../adr/0001-daemon-and-thin-cli.md). Process lifecycle, locking, spawn contract, readiness probing, and shutdown ordering are specified in [process-model.md](process-model.md) (`SYS-03`–`SYS-05`).

## Architecture

The control plane runs as a long-lived foreground daemon (`strix daemon`) owning Gateway and Engine; CLI commands are short-lived, stateless clients talking to `control.sock`.

```
 terminal A                 terminal B / script / CI
 ┌────────────┐             ┌────────────┐
 │ strix CLI  │             │ strix CLI  │   thin client, short-lived process
 └─────┬──────┘             └─────┬──────┘
       │  HTTP/JSON over UDS (control.sock, 0600)
       ▼                          ▼
 ┌──────────────────────────────────────────┐
 │ strix daemon (Supervisor)                │
 │  ├─ control server (front-end)           │
 │  ├─ core: state machine, spawn, ordered  │
 │  │   shutdown, death pipe                │
 │  └─ instance lock (flock), inherited fd  │
 └───────┬───────────────────────┬──────────┘
         │ spawn/wait/signal     │ spawn/wait/signal
         ▼                       ▼
   ┌──────────┐   gRPC/UDS   ┌──────────┐
   │ Gateway  │─────────────►│  Engine  │
   └──────────┘  (run-X/…)   └──────────┘
```

| Component | Role |
| --- | --- |
| `strix` client | Parses flags with Cobra, calls the control API, prints output, returns exit code. Stateless. |
| Control server | Front-end to Supervisor core; translates HTTP requests into `Command` messages. |
| Supervisor core | Sole owner of runtime state. Contains state machine, spawn/readiness, and shutdown ordering. |
| Gateway, Engine | Child processes spawned and managed by Supervisor core. |

## Entry Point

A single binary `strix` (`controlplane/cmd/strix`) provides both `strix daemon` and all client subcommands.

`strix daemon` runs in the foreground, logging to `stdout`/`stderr` (directly usable by systemd, Docker, and CI).

## Commands

| Command | Behavior |
| --- | --- |
| `strix daemon [--gateway-bin <path>] [--engine-bin <path>]` | Run the Supervisor in the foreground: validate runtime dir, acquire `flock`, load config pointer, bind `control.sock`. Optional flags override sibling binary resolution for local dev/testing. |
| `strix config <path>` | Canonicalize `<path>` to an absolute path and send `PUT /v1/config`. Daemon validates YAML (only when `Idle`); on success atomically updates `$XDG_CONFIG_HOME/strix/config.path`. Errors fail here rather than waiting for `serve`. |
| `strix serve [-p] [data.jsonl...]` | Start the data plane. Always re-reads and re-validates config from disk before spawning any child. `-p/--precache` loads entries from one or more datasets before serving. Streams NDJSON progress. |
| `strix ask [options] "<prompt>"` | Query the cache; `-l/--llm` forwards a miss upstream; `-r/--roundtrip` reports proxy receive-to-found time (measurement error accepted) |
| `strix stop` | Gracefully stop child processes in deterministic order (`SYS-03`); no process-group kill; daemon stays alive. Idempotent. First step of `stop` → `config` → `serve`. |
| `strix quit` | Stop the data plane (if running) and terminate the daemon. Idempotent. |
| `strix status [--json]` | Print the current daemon state snapshot. |

## Config Flow and Minimal YAML Schema

1. Client canonicalizes `<path>` to an absolute path and sends `PUT /v1/config`. Requires a running daemon (otherwise exits `3`).
2. Daemon (only in `Idle`) parses and validates the YAML file. On error, it returns detailed diagnostics and leaves the existing pointer untouched.
3. On success, the daemon writes `$XDG_CONFIG_HOME/strix/config.path` (default `$HOME/.config/strix/config.path`, containing the absolute path) atomically via a temporary file in the same directory, `fsync`, and `rename`, so an interrupted write never corrupts the pointer.
4. `serve` always re-reads and re-validates the config file from disk before spawning any child, since file contents may change after `strix config`. Validation during `strix config` provides early feedback, not a cached source of truth.
5. On startup, the daemon reads `config.path` and validates the target file. If missing or invalid, the daemon still starts in `Idle` with `config_error` populated in `status` and rejects `serve` (`invalid_config`). Refusing to start would lock the user out of fixing the config, since `strix config` requires a running daemon.

Parsed configuration lives in daemon memory, not in Cobra (clients exit after each command).

**Trade-off:** The pointer under `$XDG_CONFIG_HOME/strix/config.path` is global per user across checkouts. Tests and benchmarks isolate themselves by setting `XDG_CONFIG_HOME` to a temporary directory.

### Minimal YAML Schema

```yaml
gateway:
  listen_addr: "127.0.0.1:8080"   # required, valid host:port

shutdown:                         # optional; defaults shown
  gateway_timeout: 5s             # > 0
  engine_timeout: 3s              # > 0
  daemon_cap: 10s                 # > 0; warn if gateway_timeout + engine_timeout >= daemon_cap
```

Child binary paths do **not** live in YAML. `strix daemon` resolves `strix-gateway` and `strix_engine` as siblings of `os.Executable()` (after `filepath.EvalSymlinks`), keeping YAML portable across checkouts and machines. For local dev/testing (e.g., swapping a Debug/ASan/TSan C++ Engine build without re-staging), `strix daemon` accepts optional `--gateway-bin` and `--engine-bin` override flags; Go unit tests inject paths directly via struct fields.

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | General error |
| `2` | CLI syntax / usage error |
| `3` | Daemon not running or unreachable |
| `4` | State conflict (`already_serving`, `not_running`, `stopping`, or daemon already exists) |
| `5` | Timeout |

When the daemon is unreachable, the client prints a hint instructing the user to run `strix daemon` and exits `3`. It never auto-spawns the daemon.

## Supervisor State Machine and Concurrency Model

Four states: `Idle`, `Starting`, `Running`, `Stopping`. There is no `Failed` state; the most recent failure is recorded in the snapshot's `last_error` field.

### Transitions

| From | Event | To |
| --- | --- | --- |
| `Idle` | Valid `serve` | `Starting` |
| `Starting` | Both children healthy | `Running` |
| `Starting` | `stop`, `quit`, or error | `Stopping` |
| `Running` | `stop`, `quit` | `Stopping` |
| `Running` | Unexpected child death | `Stopping` (sets `last_error`) |
| `Stopping` | Both children reaped | `Idle` |

### Command Acceptance by State

| Command | `Idle` | `Starting` | `Running` | `Stopping` |
| --- | --- | --- | --- | --- |
| `serve` | OK | `already_serving` | `already_serving` | `stopping` (not queued) |
| `stop` | OK (no-op) | Cancel startup | OK | Wait for completion (idempotent) |
| `config` | OK | Reject | Reject | Reject |
| `status`, `quit` | Always OK | Always OK | Always OK | Always OK |

### Concurrency Model

A single actor goroutine owns all mutable state. Control server handlers send `Command{kind, args, reply}` over a channel. State is published as an immutable `atomic.Pointer[Snapshot]` so `status` reads never block on the actor.

- **Trade-off:** Eliminates lock-order bugs and makes every transition sequential and table-testable, at the cost of one layer of indirection compared to a mutex+CAS design (which tends to leak invariants as the core grows).

### Cancellation, Waiters, and Escalation

- **`Starting` cancellation:** The startup pipeline runs in a dedicated goroutine with a derived `context`. `stop` or `quit` cancels it and tears down any already-spawned child in order (`SYS-03`).
- **Concurrent `stop`/`quit` waiters:** Entering `Stopping` broadcasts completion to all concurrent waiters. If `quit` arrives while already `Stopping` (from an earlier `stop`), it escalates the shutdown target so the daemon exits upon completion instead of returning to `Idle`.

### `serve` Progress Stream

`POST /v1/serve` returns an NDJSON event stream across phases: `config` (re-read and validate config; errors stop `serve` before any spawn), `spawn` (child launch and active readiness probing), and `running`.

- **Non-blocking fan-out:** The `Starting` goroutine must never block on a slow or disconnected HTTP client. Progress subscribers use buffered channels and drop/detach when full or closed.
- **Client Ctrl-C:** Stops waiting on the stream and prints a notice that `serve` continues in the background; cancellation is explicit via `strix stop`.

## Control Protocol

**HTTP/JSON over UDS** (`control.sock`), versioned under `/v1/`.

- **Trade-offs:** Debuggable with `curl --unix-socket`, script-friendly, supports NDJSON streaming, and reusable for future observability (`/metrics`). Lacks generated schemas, mitigated by sharing Go request/response types in a single module package (avoiding gRPC codegen and client startup overhead).

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/status` | Return current state snapshot |
| `PUT /v1/config` | Validate and set config pointer |
| `POST /v1/serve` | Start `serve`, streaming NDJSON progress events |
| `POST /v1/stop` | Stop data plane |
| `POST /v1/quit` | Stop data plane, flush HTTP `200 OK`, close listener, and exit daemon |

- **Error format:** `{"error":{"code":"already_serving","message":"..."}}`. State conflicts return HTTP `409 Conflict`. Error codes map directly to exit codes `0`–`5`.
- **`POST /v1/quit` ordering:** Data plane shutdown finishes, then the HTTP `200 OK` response is flushed to the client *before* closing the listener and exiting, preventing the client from observing `EOF`/connection reset.
- **Path canonicalization:** Because daemon `cwd` may differ from client `cwd`, the client converts file paths to absolute paths before sending. The daemon opens files using its own UID/permissions.
- **Client timeouts:** `2s` connect timeout. `stop` and `quit` wait for the daemon shutdown cap (`10s`) plus a small margin.

## `strix status`

| Field | Meaning |
| --- | --- |
| `state` | `Idle`, `Starting`, `Running`, or `Stopping` |
| `uptime` | Daemon uptime |
| `config_path` | Absolute path currently pointed to by `config.path` |
| `config_error` | Config load/validation error at daemon startup, if any |
| `pids` | PIDs of Gateway and Engine (when active) |
| `last_error` | Most recent error causing a return to `Idle` |

This is the initial observability anchor. `status --verbose` (fetching relaxed-atomic counters from Engine via a `Stats` RPC) is deferred to the observability design.

## Security Model

- **Threat model:** Other local users on the same machine.
- Runtime directory is mode `0700`; `control.sock` and `gateway.sock` are mode `0600`.
- `SO_PEERCRED` UID verification is enforced in a `net.Listener.Accept()` wrapper (rejecting mismatched UIDs before `net/http` reads any bytes) as defense in depth.
- No TCP control listener is opened. Client and daemon share the same UID, so daemon file reads do not escalate privilege.

## Failure Modes

| Scenario | Behavior |
| --- | --- |
| Second daemon started | `flock` fails, prints metadata hint, exits `4`, spawns nothing |
| Daemon receives `SIGKILL` | Children self-terminate via Death Pipe EOF; lock stays held until last child exits; next daemon cleans `run-*` and starts |
| Child dies while `Running` | Fail-stop: remaining child torn down in order, returns to `Idle`, sets `last_error` |
| Child dies during readiness probe | Probe context cancels immediately; returns to `Idle` with child exit error without burning timeout |
| Engine fails to exit within timeout | Escalates to `SIGKILL` |
| Client disconnects mid-`serve` | `serve` continues in the background |
| Two concurrent `serve` calls | One succeeds; the other receives `already_serving` (HTTP 409, exit `4`) |
| `serve` while `Stopping` | Rejected with `stopping` (not queued) |
| Terminal closed (`SIGHUP`) | Treated as `quit` |
| Runtime dir has wrong mode/owner or is a symlink | Daemon refuses to start |
| Missing/corrupt `config.path` or target file at startup | Daemon starts in `Idle` with `config_error`; `serve` rejected with `invalid_config` until fixed via `strix config` |
| Config file modified after `strix config` | `serve` re-reads and re-validates; errors abort `serve` before spawning any child |

## Precache
Streaming JSONL: two passes (line count, then stream), per-RPC timeout, load-shedding abort threshold.

## Verification and Test Plan

- **State machine:** Table-driven tests across all `(state, command)` pairs under `-race`; concurrent `serve` calls; `stop` during `Starting`; `quit` escalating `Stopping`; slow/disconnected NDJSON subscriber.
- **Mutual exclusion:** Start two daemons; the second must exit `4` without spawning anything.
- **Crash recovery:** `kill -9` the daemon and restart; verify `flock` stays held until all children exit and stale `run-*` directories are cleaned.
- **`Setpgid` regression:** Spawn child with and without `Setpgid`, send `SIGINT` to the foreground process group, verify isolation.
- **Lock FD inheritance:** Verify `/proc/<pid>/fd` of Gateway and Engine contains `fd 4` (`strix.lock`) throughout their lifetime; after `kill -9` of daemon, external `flock` fails until the last child exits.
- **Shutdown ordering & timeouts:** Inject delay into Gateway and verify Engine never receives `SIGTERM` before Gateway exits; verify timeout escalation to `SIGKILL` (`5s`/`3s`/`10s` defaults) and warning when `gateway_timeout + engine_timeout >= daemon_cap`.
- **Active readiness fast-fail:** Verify child crash during startup aborts probing immediately rather than hitting timeout; verify Gateway fails `serve` if public TCP bind fails.
- **Config flow:** Verify atomic `config.path` write (interrupted write leaves no corrupt pointer), invalid config preserves previous pointer, tests isolate via temporary `XDG_CONFIG_HOME`, and `serve` re-reads files modified after `strix config`.
- **End-to-end:** Exercise real compiled binaries across exit codes `0`–`5`, `SIGHUP`, and `SO_PEERCRED`.

## Superseded

A single PID lockfile, one merged `stop`/`quit` command, and process-group kill on shutdown (see [ADR-0001](../adr/0001-daemon-and-thin-cli.md)).
