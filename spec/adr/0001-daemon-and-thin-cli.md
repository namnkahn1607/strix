# ADR-0001: Long-Lived Daemon and Thin CLI

- **Status:** Accepted
- **Date:** 2026-11-05 (integrated 2026-12-19)
- **Scope:** Control plane (Go)

## Context

The superseded design overloaded a single PID lockfile for two distinct responsibilities: mutual exclusion (preventing two running instances) and control-channel discovery (finding a PID to signal). `stop` and `quit` were merged into one command, and shutdown signaled the entire process group.

That design suffered from four structural flaws:
1. Orphaned lockfiles after `SIGKILL`.
2. PID reuse causing signals to target the wrong process.
3. TOCTOU races between checking and writing the lockfile.
4. No deterministic shutdown ordering between child processes.

## Goals

- **G1.** At most one daemon per runtime directory, enforced by the kernel rather than file existence.
- **G2.** Externally controllable (benchmark scripts, CI, systemd) and usable from multiple terminals simultaneously.
- **G3.** Deterministic shutdown ordering. Death Pipes act strictly as a crash-path safety net when the daemon dies abruptly.
- **G4.** All invariants live inside the Supervisor core. Front-ends (CLI, control server, tests) only translate requests.
- **G5.** Clear anchor points for future observability (designed in a separate document).

## Decision

The Supervisor runs as a long-lived foreground daemon (`strix daemon`) that owns the full lifecycle of Gateway and Engine and exposes a versioned local HTTP/JSON control API over a Unix Domain Socket (`control.sock`).

Every `strix <cmd>` invocation is a short-lived, stateless client process that connects to `control.sock`, issues a request, renders the result, and returns a defined exit code.

### Consequences

- Cobra is used according to its design: one process per command execution, with no sticky flag state leaking across invocations.
- Mutual exclusion is decoupled from PID lookup; once the control socket replaces PID signaling, PID lockfiles have no remaining purpose.
- In exchange, the control plane maintains a versioned `/v1/` IPC protocol (see [cli.md](../design/cli.md)).

## MVP Non-Goals

- Multiple daemon instances for the same user.
- Auto-spawning the daemon when a client runs (tmux style).
- Interactive REPL (`strix shell`).
- Remote control over TCP.
- Operating systems other than Linux.
- Automatic restart of crashed child processes.
- Hot-reloading configuration while `Running`. Changing config between runs uses `stop` → `config` → `serve`.

## Rejected Alternatives

| Alternative | Why rejected |
| --- | --- |
| REPL inside Supervisor | Couples UI lifecycle to service lifecycle; cannot be driven externally; child logs interleave with the prompt; Cobra is not designed for repeated `Execute` calls (flags leak across commands). |
| PID lockfile | Orphaned after `SIGKILL`, vulnerable to PID reuse and TOCTOU check-then-write races; unnecessary once control moves to a UDS. |
| Abstract UDS (`@strix`) as lock | Cleaned up by the kernel on death, but lacks filesystem permission bits, is bound to the network namespace, and cannot hold diagnostic metadata. |
| gRPC for control API | Reasonable option, but adds codegen, an extra dependency surface, and client startup overhead for a small local control API. |
| Auto-spawning daemon (tmux style) | Spawns background processes implicitly, obscuring who owns their lifecycle. |
| systemd as supervisor | Outside MVP scope. The daemon remains systemd-friendly (foreground execution, `SIGTERM` handling, `Type=simple`). |
