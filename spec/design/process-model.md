# Process Model

This is a system application with no consumer public API.

Enforces invariants `SYS-01` through `SYS-05`. Design rationale for the daemon model is recorded in [ADR-0001](../adr/0001-daemon-and-thin-cli.md); CLI commands and the control protocol are specified in [cli.md](cli.md).

## Processes

| Process | Binary | Role |
| --- | --- | --- |
| Supervisor | `strix` (`strix daemon`) | Long-lived foreground daemon; owns state machine, runtime directory, instance lock, control socket, and child lifecycles (`SYS-02`). |
| HTTP Gateway | `strix-gateway` | Control plane request entry; serves public TCP listener and internal `gateway.sock` health endpoint. |
| Vector Engine | `strix_engine` | Data plane: vector storage, embedding inference, and gRPC server over `engine.sock`. |

## Runtime Directory

- **Path:** `$XDG_RUNTIME_DIR/strix`, falling back to `/tmp/strix-<uid>`.
- **Validation:** On startup, the daemon rejects the directory if it is not a real directory (checked via `lstat`, never following symlinks), is not owned by the current `euid`, has mode other than `0700`, or resides under WSL2 `/mnt/*` (`flock` on DrvFs is unreliable).
- **Contents:**
  - `strix.lock` — instance lock file (mode `0600`).
  - `control.sock` — Supervisor HTTP/JSON control UDS (mode `0600`).
  - `run-XXXXXX/` — per-`serve` temporary directory created via `mkdtemp` (mode `0700`), containing:
    - `engine.sock` — Gateway-to-Engine gRPC socket (also used by Supervisor for readiness probing).
    - `gateway.sock` — internal Gateway UDS (mode `0600`) serving `/healthz` for readiness probing and acting as an anchor for future observability.
- Configuration pointer storage lives separately under `$XDG_CONFIG_HOME/strix/config.path` (see [cli.md](cli.md)).

## Instance Lock (`SYS-04`)

- The daemon opens `strix.lock` with `O_CREAT|O_RDWR|O_CLOEXEC` (mode `0600`) and calls `flock(LOCK_EX|LOCK_NB)` (`flock`-only contract).
- If `flock` fails with `EWOULDBLOCK`, another daemon owns the runtime directory: the new process reads advisory JSON metadata (`pid`, `started_at`, `control_sock`) from `strix.lock` for diagnostics and exits with code `4` without spawning any child.
- On lock acquisition, the daemon writes its advisory JSON metadata into `strix.lock`. Metadata is informational only; the kernel lock is authoritative, so leftover files are harmless.
- **Never `unlink` `strix.lock` on shutdown.** Unlinking a `flock`'d inode lets a concurrent starter create and lock a new inode while the previous daemon or its children still hold the old one. Only `control.sock` and `run-*` directories are removed.
- **Lock scope:** Held for the entire daemon lifetime, not per `serve`. Because the daemon is the sole spawner of Gateway and Engine, one daemon guarantees at most one Engine and eliminates the race where concurrent starts spawn two Engines.
- **FD inheritance:** The lock FD is passed to both children via `ExtraFiles` (`fd 4`). Because `flock` binds to the open file description, the lock remains held until the last child holding it exits—even if the daemon dies via `SIGKILL`. Both children follow least privilege and must never touch or close `fd 4`; bulk FD closing (e.g., `closefrom`) is forbidden (`SYS-04`).

## Daemon Startup and Shutdown Sequences

### Startup

1. Resolve and validate the runtime directory.
2. Acquire `flock(LOCK_EX|LOCK_NB)` on `strix.lock` and write JSON metadata.
3. Clean stale artifacts: remove any leftover `run-*` directories and `control.sock` (safe because the exclusive lock rules out any active instance).
4. Read `$XDG_CONFIG_HOME/strix/config.path`, then parse and validate the referenced YAML config. If missing or invalid, log a warning and still start in `Idle` with `config_error` populated in status (so the user can fix it via `strix config` rather than being locked out).
5. Install handlers for `SIGINT`, `SIGTERM`, and `SIGHUP`; all three route into the `quit` path.
6. Bind `control.sock` (`umask 0177`, `chmod 0600`). `unlink` followed by `bind` is race-free because `flock` guarantees mutual exclusion.
7. Transition to `Idle`, log `"ready"`, and begin serving control requests.

### Shutdown

Triggered by `quit` or `SIGINT`/`SIGTERM`/`SIGHUP`:
1. Stop the data plane in order if active (see below).
2. If triggered by `POST /v1/quit`, flush the HTTP `200 OK` response to the requesting client.
3. Close the control listener.
4. Briefly drain any remaining in-flight control requests.
5. Remove `control.sock` and `run-*` directories (**never** `strix.lock`).
6. Exit (the kernel releases `flock` when the last process holding the open file description terminates).

## Child Spawn Contract (`SYS-04`, `SYS-05`)

- `stdin`: `/dev/null`.
- `stdout` and `stderr`: inherited directly from the daemon. Each child prefixes its log lines with `[gateway]` or `[engine]`. The daemon stays off the log path, avoiding backpressure and `SIGPIPE` when the daemon dies. Structured pipe-based log capture (labeling, file rotation) is deferred to observability.
- Process group: `SysProcAttr.Setpgid = true` (`SYS-05`). A terminal `SIGINT` (Ctrl-C) sent to the foreground daemon's process group reaches only the daemon; children receive signals exclusively via explicit `kill(2)` from Supervisor.
- Shared Go/C++ `ExtraFiles` FD contract:
  - `fd 3` (`ExtraFiles[0]`): Death Pipe read end. The parent creates the pipe with `O_CLOEXEC`, passes the read end via `ExtraFiles`, closes its own copy of the read end immediately after `Start()`, and keeps the write end open until daemon shutdown or death.
  - `fd 4` (`ExtraFiles[1]`): `strix.lock` FD.
- Note on direction: the Death Pipe carries daemon-to-child EOF detection (parent holds write end; child reads `fd 3`), whereas logs flow child-to-parent over inherited `stdout`/`stderr`.

## Startup Order and Active Readiness Probing

1. Create a per-`serve` `run-XXXXXX/` directory (mode `0700`).
2. Spawn Engine pointing at `run-XXXXXX/engine.sock`. Supervisor actively probes `grpc.health.v1.Health/Check` over `engine.sock` with exponential backoff and a bounded timeout, waiting for `SERVING`.
3. Only after Engine reports `SERVING`, spawn Gateway pointing at `run-XXXXXX/gateway.sock` and the configured public TCP `listen_addr`.
   - **Gateway bind ordering (required):** Gateway binds its public TCP listener *first* (failing fast on bind errors such as `EADDRINUSE`), and only *then* begins serving `200 OK` on `GET /healthz` over `gateway.sock`. This prevents false-positive readiness.
   - Supervisor actively probes `GET /healthz` over `gateway.sock` with exponential backoff and a bounded timeout.
4. **Fast-fail on child exit:** Each readiness probe runs with a context cancelled immediately if that child's `Wait()` goroutine observes process exit (or if `stop`/`quit` cancels `Starting`), so a crashed child fails immediately with its exit status instead of waiting out the full readiness timeout.

## Ordered Shutdown (`SYS-03`)

- **Graceful path** (`stop`, `quit`, `SIGINT`/`SIGTERM`/`SIGHUP`, or unexpected child exit):
  1. Send `SIGTERM` to Gateway and wait for in-flight request drain up to `gateway_timeout` (default `5s`), escalating to `SIGKILL` on expiry.
  2. Send `SIGTERM` to Engine and wait up to `engine_timeout` (default `3s`), escalating to `SIGKILL` on expiry.
  3. Bounded overall by `daemon_cap` (default `10s`).
  - All three timeouts are configurable in YAML (see [cli.md](cli.md)). If `gateway_timeout + engine_timeout >= daemon_cap`, the daemon logs a warning on startup/config validation.
  - Accepted MVP trade-off: upstream-forwarded requests taking longer than `gateway_timeout` are aborted on shutdown.
- **Crash path** (daemon `SIGKILL` or OOM): The kernel closes the Death Pipe write end automatically; both children observe EOF simultaneously on `fd 3` and self-terminate without ordering guarantees. Graceful shutdown never relies on the Death Pipe.

## Child Monitoring and Signal Handling

- Supervisor spawns one waiter goroutine per child calling `os.Process.Wait()` (backed by `pidfd` on Linux with Go ≥ 1.23).
- Unexpected child death sends an event to the Supervisor core. Policy is **fail-stop**: tear down the remaining child in order, return to `Idle`, and record `last_error`. Children are not auto-restarted (restarting Engine loses cold cache and masks underlying faults).
- Engine handles `SIGTERM` and Death Pipe (`fd 3`) EOF in a `signalfd`/`epoll` loop.
- Gateway handles `SIGTERM` drain and monitors Death Pipe (`fd 3`) EOF in a dedicated goroutine.

## IPC

- Gateway → Engine: gRPC over `run-XXXXXX/engine.sock`.
- Supervisor → Engine (readiness): `grpc.health.v1.Health` over `run-XXXXXX/engine.sock`.
- Supervisor → Gateway (readiness): HTTP `GET /healthz` over `run-XXXXXX/gateway.sock`.

## Verified Platform Assumptions

- Gateway and Engine do not touch or close inherited FDs, including `fd 4`.
- Go `ExtraFiles` clears `O_CLOEXEC` on duplicated child FDs as expected.
- Go > 1.23 provides `pidfd`-backed `os.Process` waiting on Linux.
- `flock` works correctly on WSL2 outside `/mnt/*`.
- `SysProcAttr.Setpgid` isolates children from terminal `SIGINT` on Linux.
