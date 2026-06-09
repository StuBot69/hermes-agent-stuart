"""
/route slash command handler for Hermes CLI.

Provides live routing table management:
  /route                    — show current routing table + health
  /route show               — show current routing table + health
  /route set <task> <model> — set routing for a task type
  /route reset              — reset to config.yaml defaults
  /route health             — show detailed health probe results
  /route models [provider]  — list available models (free models highlighted)

This module is self-contained. It creates its own TaskRouter and
ModelHealthChecker instances, independent of the agent's main loop.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Helpers ─────────────────────────────────────────────────────────────────

def _format_table(headers: List[str], rows: List[List[str]]) -> str:
    """Format a simple text table."""
    if not rows:
        return "  (empty)"

    # Calculate column widths
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))

    # Build format string
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)

    lines = []
    lines.append(fmt.format(*headers))
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append(fmt.format(*row))

    return "\n".join(lines)


def _health_indicator(healthy: bool, latency_ms: float = 0.0) -> str:
    """Return a short health status string."""
    if healthy:
        if latency_ms > 0:
            return f"✓ ({latency_ms:.0f}ms)"
        return "✓"
    return "✗"


# ── Command handler ─────────────────────────────────────────────────────────

def handle_route_command(
    args: str,
    config: Dict[str, Any],
    task_router: Any = None,
    health_checker: Any = None,
    manual_model_id: Optional[str] = None,  # For /route code|validate|plan|think
) -> str:
    """Handle /route command. Returns display string.

    Args:
        args: Command arguments (everything after "/route").
        config: Loaded config.yaml dict.
        task_router: Optional TaskRouter instance. Created on first call.
        health_checker: Optional ModelHealthChecker instance. Created on first call.

    Returns:
        Formatted string to display to the user.
    """
    # Lazy-create router and health checker
    if task_router is None:
        from agent.task_router import TaskRouter
        task_router = TaskRouter(config=config)

    if health_checker is None:
        from agent.model_health import ModelHealthChecker
        health_checker = ModelHealthChecker()

    parts = args.strip().split() if args.strip() else []
    subcommand = parts[0].lower() if parts else "show"

    if subcommand == "show" or subcommand == "":
        return _cmd_show(task_router, health_checker)
    elif subcommand == "set":
        return _cmd_set(parts[1:], task_router)
    elif subcommand == "reset":
        return _cmd_reset(task_router)
    elif subcommand == "health":
        return _cmd_health(health_checker)
    elif subcommand == "models":
        return _cmd_models(parts[1:], config)
    elif subcommand == "on":
        return _cmd_on(config)
    elif subcommand == "off":
        return _cmd_off()
    elif subcommand == "choose":
        return _cmd_choose(parts[1:], task_router, config)
    elif subcommand in ("code", "validate", "plan", "think"):
        # Manual Mode direct routing: /route code, /route validate, etc.
        return _cmd_manual_route(subcommand, task_router, config)
    else:
        return (
            f"Unknown subcommand: {subcommand}\n"
            "Usage: /route [show|set|reset|health|models|on|off|choose|code|validate|plan|think]"
        )


def _cmd_on(config: Dict[str, Any]) -> str:
    """Enable Automatic Mode: autonomous task-based model routing."""
    try:
        from agent.routing_middleware import enable_automatic_mode
        result = enable_automatic_mode(config)
        return result
    except Exception as e:
        return f"✗ Error enabling Automatic Mode: {e}"


def _cmd_off() -> str:
    """Disable routing, return to Manual Mode."""
    try:
        from agent.routing_middleware import disable_automatic_mode
        result = disable_automatic_mode()
        return result
    except Exception as e:
        return f"✗ Error disabling routing: {e}"


def _cmd_choose(args: List[str], task_router, config: Dict[str, Any]) -> str:
    """
    Enable Manual Mode: disable all autonomous routing.
    User must explicitly route with /route code|validate|plan|think.
    """
    try:
        from agent.routing_middleware import disable_automatic_mode
        result = disable_automatic_mode()
        return result
    except Exception as e:
        return f"✗ Error enabling Manual Mode: {e}"


# Manual Mode: task type → default model mapping
_MANUAL_TASK_MODEL: Dict[str, str] = {
    "coding": "poolside/laguna-m.1:free",
    "validation": "nvidia/nemotron-3-nano-30b-a3b:free",
    "planning": "z-ai/glm-4.5-air:free",
    "reasoning": "openrouter/owl-alpha",
}

# Manual Mode: task type → display label
_MANUAL_TASK_LABEL: Dict[str, str] = {
    "coding": "Code → Laguna",
    "validation": "Validate → Nemotron",
    "planning": "Plan → GLM",
    "reasoning": "Think → OWL",
}


def _cmd_manual_route(command: str, task_router, config: Dict[str, Any]) -> str:
    """
    Handle Manual Mode explicit routing: /route code|validate|plan|think.
    Only routes if Manual Mode is active.
    """
    from agent.routing_middleware import _is_manual, notify_routing_failure

    # Guard: only allow explicit routing in Manual Mode
    if not _is_manual():
        return "⚠ Manual routing commands require Manual Mode. Use /route choose first, or /route on for Automatic Mode."

    task_type = _MANUAL_TASK_MODEL.get(command)
    if not task_router:
        try:
            from agent.task_router import TaskRouter
            task_router = TaskRouter(config=config)
        except Exception as e:
            return f"✗ Error creating router: {e}"

    if command not in _MANUAL_TASK_MODEL:
        notify_routing_failure(f"Unknown manual command: {command}")
        return f"✗ Unknown manual command: {command}"

    model_id = _MANUAL_TASK_MODEL[command]
    label = _MANUAL_TASK_LABEL[command]

    # Guard: if the resolved model is unhealthy, notify and refuse
    from agent.routing_middleware import _router as _mw_router, get_routing_status
    try:
        task_router.set_routing(command, model_id)
        return f"✓ Manual routing: {label}"
    except Exception as e:
        failure_msg = f"Requested model did not accept the task. No routing performed."
        notify_routing_failure(failure_msg)
        return f"✗ {failure_msg} ({e})"


def _cmd_show(task_router, health_checker) -> str:
    """Show current routing table with health status and mode."""
    table = task_router.get_routing_table()
    routing = table["routing"]
    fallbacks = table["fallbacks"]
    health = table["health"]

    # Get dual-mode state
    mode_label = "unknown"
    try:
        from agent.routing_middleware import get_routing_mode
        mode_info = get_routing_mode()
        mode_label = mode_info.get("mode_label", "unknown")
    except Exception:
        pass

    lines = []
    lines.append("╔══════════════════════════════════════════════════════════════╗")
    lines.append("║                    MODEL ROUTING TABLE                       ║")
    lines.append("╠══════════════════════════════════════════════════════════════╣")
    lines.append(f"║  Mode: {mode_label.upper():<53}║")
    lines.append("╠══════════════════════════════════════════════════════════════╣")

    # Primary routing
    lines.append("║  PRIMARY ROUTING:                                            ║")
    lines.append("╠══════════════════════════════════════════════════════════════╣")

    headers = ["Task Type", "Model", "Health"]
    rows = []
    for task_type in ("coding", "planning", "reasoning", "validation", "execution", "other"):
        model = routing.get(task_type, "(not set)")
        h = health.get(model, {})
        h_str = _health_indicator(h.get("healthy", True), h.get("latency_ms", 0.0))
        rows.append([task_type, model, h_str])

    table_str = _format_table(headers, rows)
    for line in table_str.split("\n"):
        lines.append(f"║  {line:<60}║")

    lines.append("╠══════════════════════════════════════════════════════════════╣")
    lines.append("║  FALLBACKS:                                                  ║")
    lines.append("╠══════════════════════════════════════════════════════════════╣")

    for task_type in ("coding", "planning", "reasoning", "validation", "execution", "other"):
        fb_list = fallbacks.get(task_type, [])
        if fb_list:
            lines.append(f"║  {task_type}:")
            for i, fb in enumerate(fb_list):
                h = health.get(fb, {})
                h_str = _health_indicator(h.get("healthy", True), h.get("latency_ms", 0.0))
                prefix = "    ├─" if i < len(fb_list) - 1 else "    └─"
                lines.append(f"║  {prefix} {fb} [{h_str}]")

    lines.append("╠══════════════════════════════════════════════════════════════╣")
    lines.append("║  ACTIVE SESSIONS:                                            ║")
    lines.append("╠══════════════════════════════════════════════════════════════╣")

    sessions = table.get("sessions", {})
    if sessions:
        for sid, tasks in sessions.items():
            lines.append(f"║  Session: {sid[:40]}")
            for tt, model in tasks.items():
                lines.append(f"║    {tt} → {model}")
    else:
        lines.append("║  (no active sessions)")

    lines.append("╚══════════════════════════════════════════════════════════════╝")
    lines.append("")
    lines.append("Commands: /route on | /route choose | /route code|validate|plan|think | /route show | /route set | /route reset | /route health | /route models")

    return "\n".join(lines)


def _cmd_set(args: List[str], task_router) -> str:
    """Set routing for a task type."""
    if len(args) < 2:
        return "Usage: /route set <task_type> <model_id>\nTask types: coding, planning, reasoning, validation, execution, other"

    task_type = args[0].lower()
    model_id = " ".join(args[1:])  # Model IDs can contain spaces

    from agent.task_router import TASK_TYPES
    if task_type not in TASK_TYPES:
        return f"Unknown task type: {task_type}. Must be one of: {', '.join(TASK_TYPES)}"

    try:
        task_router.set_routing(task_type, model_id)
        return f"✓ Routing updated: {task_type} → {model_id}"
    except Exception as e:
        return f"✗ Error: {e}"


def _cmd_reset(task_router) -> str:
    """Reset routing to config defaults."""
    try:
        task_router.reset_to_defaults()
        return "✓ Routing reset to config.yaml defaults"
    except Exception as e:
        return f"✗ Error: {e}"


def _cmd_health(health_checker) -> str:
    """Show detailed health probe results."""
    all_health = health_checker.get_all_health()

    if not all_health:
        return "No health data available. Health checker may not be running."

    lines = []
    lines.append("╔══════════════════════════════════════════════════════════════╗")
    lines.append("║                    MODEL HEALTH STATUS                       ║")
    lines.append("╠══════════════════════════════════════════════════════════════╣")

    headers = ["Model", "Status", "Latency", "Last Checked", "Error"]
    rows = []
    for model_id, info in sorted(all_health.items()):
        healthy = info.get("healthy", True)
        status = "✓ Healthy" if healthy else "✗ Unhealthy"
        latency = f"{info.get('latency_ms', 0):.0f}ms" if info.get('latency_ms', 0) > 0 else "-"
        last_checked = info.get('last_checked', 0)
        if last_checked > 0:
            import time
            ago = time.time() - last_checked
            if ago < 60:
                last_str = f"{ago:.0f}s ago"
            elif ago < 3600:
                last_str = f"{ago/60:.0f}m ago"
            else:
                last_str = f"{ago/3600:.1f}h ago"
        else:
            last_str = "Never"
        error = info.get('error', '')[:30] if info.get('error') else '-'
        rows.append([model_id, status, latency, last_str, error])

    table_str = _format_table(headers, rows)
    for line in table_str.split("\n"):
        lines.append(f"║  {line:<60}║")

    lines.append("╚══════════════════════════════════════════════════════════════╝")

    return "\n".join(lines)


def _cmd_models(args: List[str], config: Dict[str, Any]) -> str:
    """List available models, optionally filtered by provider."""
    provider_filter = args[0].lower() if args else None

    lines = []
    lines.append("╔══════════════════════════════════════════════════════════════╗")
    lines.append("║                    AVAILABLE MODELS                          ║")
    lines.append("╠══════════════════════════════════════════════════════════════╣")

    # Show configured routing models first
    routing = config.get("routing", {})
    if isinstance(routing, dict) and routing:
        lines.append("║  Configured routing models:                                  ║")
        for task_type, model in routing.items():
            free_tag = " [FREE]" if ":free" in model else ""
            lines.append(f"║    {task_type}: {model}{free_tag}")
        lines.append("║")

    # Show local models
    local_models = config.get("local_models", {})
    if isinstance(local_models, dict) and local_models:
        lines.append("║  Local models:                                               ║")
        for name, cfg in local_models.items():
            model_path = cfg.get("model", name) if isinstance(cfg, dict) else name
            lines.append(f"║    {name} ({model_path})")
        lines.append("║")

    # Show OpenRouter models from providers config
    providers = config.get("providers", {})
    if isinstance(providers, dict):
        or_cfg = providers.get("openrouter", {})
        if isinstance(or_cfg, dict):
            or_models = or_cfg.get("models", [])
            if or_models:
                lines.append("║  OpenRouter models (from config):                            ║")
                for m in or_models[:20]:  # Limit display
                    free_tag = " [FREE]" if ":free" in str(m) else ""
                    lines.append(f"║    {m}{free_tag}")
                if len(or_models) > 20:
                    lines.append(f"║    ... and {len(or_models) - 20} more")
                lines.append("║")

    lines.append("║  Use /route set <task> <model> to change routing             ║")
    lines.append("╚══════════════════════════════════════════════════════════════╝")

    return "\n".join(lines)
