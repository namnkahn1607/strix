# CLI and Control Daemon

## Architecture
The control plane runs as a long-lived daemon; CLI commands are short-lived clients.

## Entry point
`make strix` builds and fetches what is missing or stale, then runs the main binary, which enters CLI mode.

## Commands
| Command | Behavior |
| ------- | -------- |
| `strix config <config-path>` | Set the path of the system-wide YAML config |
| `strix serve [-p] [data.jsonl...]` | Start the system; `-p/--precache` loads entries from one or more datasets before serving |
| `strix ask [options] "<prompt>"` | Query the cache; `-l/--llm` forwards a miss upstream; `-r/--roundtrip` reports proxy receive-to-found time (measurement error accepted) |
| `strix stop` | Gracefully stop child processes only; no process-group kill; Supervisor stays alive |
| `strix quit` | Exit CLI mode and terminate the Supervisor; children shut down gracefully |

## Precache
Streaming JSONL: two passes (line count, then stream), per-RPC timeout, load-shedding abort threshold.

## Superseded
A single PID lockfile and one merged stop/quit command. Replacement mechanisms are open (OI-07).
