# Multi-Model Routing Subsystem

## Overview

The multi-model routing subsystem automatically classifies user messages by task
type and routes each task to the best available model. It also provides live
routing control via the `/route` slash command and background health monitoring.

### Features

- **Task classification**: Messages are classified as coding, planning, reasoning,
  validation, execution, or other using keyword pattern matching
- **Per-session sticky routing**: Once a model is selected for a task type within
  a session, subsequent tasks of the same type reuse that model
- **Health-aware fallback**: Unhealthy models are automatically skipped in favor
  of fallbacks
- **Free model preference**: On OpenRouter, `:free` variants are preferred when
  available
- **Live control**: `/route` command to view and modify routing without restart
- **Background health checks**: Periodic probes of local and remote model endpoints

## Architecture

```
User Message
     │
     ▼
┌─────────────────┐
│  classify_task() │  Keyword pattern matching → task type
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TaskRouter      │  Per-session state + routing table + health cache
│  .resolve()      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────────┐
│  Model Selection │◄────│  ModelHealthChecker│  Background probe thread
│  (best model)    │     │  (health cache)   │
└────────┬────────┘     └──────────────────┘
         │
         ▼
   AIAgent (provider, model, base_url, api_key)
```

### Files

| File | Purpose |
|------|---------|
| `agent/task_router.py` | Task classification + model resolution |
| `agent/model_health.py` | Background health checker |
| `hermes_cli/route_command.py` | `/route` slash command handler |
| `hermes_cli/commands.py` | CommandDef for `/route` (1 line added) |
| `cli.py` | `_handle_route_command()` dispatch (1 line + 28-line method) |

### What was NOT changed

- `run_agent.py` — core agent loop untouched
- `model_switch.py` — existing model switching preserved
- `error_classifier.py` — existing error handling preserved
- `credential_pool.py` — existing credential management preserved

## Configuration

Add to `~/.hermes/config.yaml`:

```yaml
# Per-task-type model routing (already supported, now actually used)
routing:
  coding: qwen/qwen3-coder:free
  planning: openrouter/owl-alpha
  reasoning: openrouter/owl-alpha
  validation: qwen2.5-7b-instruct
  execution: openrouter/owl-alpha
  other: openrouter/owl-alpha

# Fallback chains per task type
fallbacks:
  coding:
    - qwen/qwen3-next-80b-a3b-instruct:free
    - qwen/qwen2.5-coder-72b:free
  planning:
    - openrouter/owl-alpha
  reasoning:
    - qwen/qwen3-next-80b-a3b-instruct:free
  validation:
    - qwen2.5-7b-instruct
  execution:
    - openrouter/owl-alpha
  other:
    - openrouter/owl-alpha

# Health check interval in milliseconds (optional, default 60000)
routing:
  probe_interval_ms: 60000
  prefer_free: true        # Prefer :free variants on OpenRouter
  task_classification: auto  # auto | manual
```

## Usage

### /route command

```
/route                    Show routing table + health status
/route show               Same as above
/route set <task> <model> Change routing for a task type
/route reset              Reset to config.yaml defaults
/route health             Show detailed health probe results
/route models             List configured models
```

Examples:

```
/route set coding qwen/qwen3-coder:free
/route set reasoning openrouter/owl-alpha
/route health
/route reset
```

### Task classification

Messages are classified using keyword patterns:

| Task Type | Example triggers |
|-----------|-----------------|
| coding | typescript, python, refactor, bug, fix, compile, git, PR |
| planning | plan, architecture, roadmap, design, pipeline, strategy |
| reasoning | explain, why, analyze, compare, trade-offs, evaluate |
| validation | review, validate, audit, verify, check, inspect, lint |
| execution | run, execute, deploy, build, install, launch |
| other | (default when no pattern matches) |

### Programmatic usage

```python
from agent.task_router import TaskRouter, classify_task

# Classify a message
task_type = classify_task("Fix the TypeScript bug")
# → "coding"

# Resolve model for a session
router = TaskRouter(config=config)
result = router.resolve("session-123", "Fix the TypeScript bug")
# → {"provider": "openrouter", "model": "qwen/qwen3-coder:free", ...}
```

## Health Checking

The `ModelHealthChecker` runs a background thread that periodically probes
registered models:

- **Local llama.cpp**: `GET http://localhost:11434/v1/models`
- **Ollama**: `GET http://localhost:11434/api/tags`
- **OpenRouter**: `POST /v1/chat/completions` with `max_tokens: 1`

Health status is shared with `TaskRouter` to avoid routing to known-unhealthy
models. The health cache is in-memory and resets on Hermes restart.

## Rollback

To completely remove the routing subsystem:

```bash
# Remove new files
rm agent/task_router.py
rm agent/model_health.py
rm hermes_cli/route_command.py
rm tests/agent/test_task_router.py
rm tests/agent/test_model_health.py
rm tests/cli/test_route_command.py

# Revert modified files (from backups)
cp backups/<timestamp>/hermes_cli/commands.py hermes_cli/commands.py
cp backups/<timestamp>/cli.py cli.py

# Or reset the branch
git checkout main
git branch -D feat/multi-model-routing
```

## Testing

```bash
# Run routing-specific tests
python -m pytest tests/agent/test_task_router.py -v
python -m pytest tests/agent/test_model_health.py -v
python -m pytest tests/cli/test_route_command.py -v

# Run all agent tests (verifies no regressions)
python -m pytest tests/agent/ -x -q
```

## Implementation Notes

- All new code is in new files — no existing files were overwritten
- `commands.py` and `cli.py` were modified (backups in `backups/`)
- Thread-safe design: `TaskRouter` and `ModelHealthChecker` use locks
- No new dependencies: uses `requests` (already installed)
- The routing table and health cache are in-memory only (no disk I/O)
- Session state is cleared on `/new` command
