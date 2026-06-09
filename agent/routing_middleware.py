"""
Task-based model routing middleware for Hermes Agent.

Integrates the TaskRouter into the agent conversation loop by:
1. Classifying each user message into a task type
2. Resolving the best model for that task from the routing table
3. Switching the agent's model/provider before the API call
4. Falling back through the chain if a model fails

This module patches AIAgent to use task-based routing without modifying
the core run_agent.py file directly.

Usage:
    from agent.routing_middleware import enable_task_routing
    enable_task_routing()  # Call once at startup

Or set in config.yaml:
    routing:
      enabled: true
      auto_switch: true
"""

import logging
import threading
from typing import Any, Dict, List, Optional

from agent.task_router import TaskRouter, classify_task, TASK_TYPES
from agent.runtime_state import update_routing_state, update_provider_state, get_runtime_state

logger = logging.getLogger(__name__)

# Global router instance
_router: Optional[TaskRouter] = None
_router_lock = threading.Lock()
_routing_enabled = False

# ── Dual-Mode Routing State ──────────────────────────────────────────────
# Default: Manual Mode. User must explicitly enable Automatic Mode.
_automatic_mode: bool = False
_manual_mode: bool = True

# Allowed specialist models per task type in Automatic Mode
_ALLOWED_AUTOMATIC_MODELS: Dict[str, List[str]] = {
    "coding": ["laguna", "poolside/laguna-m.1:free", "poolside/laguna-xs.2:free"],
    "planning": ["glm", "z-ai/glm-4.5-air:free"],
    "reasoning": ["owl", "openrouter/owl-alpha"],
    "validation": ["nemotron", "nvidia/nemotron-3-nano-30b-a3b:free"],
    "execution": ["laguna", "poolside/laguna-m.1:free"],
    "other": ["owl", "openrouter/owl-alpha"],
}

# Manual Mode explicit command → task type mapping
_MANUAL_COMMAND_MAP: Dict[str, str] = {
    "code": "coding",
    "validate": "validation",
    "plan": "planning",
    "think": "reasoning",
}


def _get_mode_label() -> str:
    """Return current routing mode label."""
    if _automatic_mode:
        return "automatic"
    return "manual"


def _is_automatic() -> bool:
    """Check if Automatic Mode is active."""
    return _automatic_mode


def _is_manual() -> bool:
    """Check if Manual Mode is active."""
    return _manual_mode


def _resolve_manual_command(command: str) -> Optional[str]:
    """
    Resolve a manual mode command to a task type.
    Returns None if not a valid manual command.
    """
    return _MANUAL_COMMAND_MAP.get(command.lower())


def _validate_model_for_task(model_id: str, task_type: str) -> bool:
    """
    In Automatic Mode, check if the resolved model is allowed for the task type.
    Always returns True in Manual Mode (user chose explicitly).
    """
    if not _automatic_mode:
        return True  # Manual Mode: user has full control
    allowed = _ALLOWED_AUTOMATIC_MODELS.get(task_type, [])
    # Check model name or provider prefix
    for m in allowed:
        if model_id.endswith(m) or model_id.startswith(m):
            return True
    return False


def notify_routing_failure(message: str) -> str:
    """
    Produce a single lightweight routing failure notification.
    Does not trigger additional routing.
    """
    # Guard: prevent cascading notifications
    logger.warning("[Routing] %s", message)
    return f"⚠ {message}"


def init_router(config: Optional[Dict[str, Any]] = None) -> TaskRouter:
    """Initialize the global TaskRouter."""
    global _router
    with _router_lock:
        if _router is None:
            _router = TaskRouter(config=config)
            logger.info("TaskRouter initialized with routing: %s", _router._routing)
        return _router


def get_router() -> Optional[TaskRouter]:
    """Get the global TaskRouter instance."""
    return _router


def resolve_model_for_message(session_id: str, user_message: str) -> Optional[Dict[str, Any]]:
    """Resolve the best model for a user message.
    
    Returns dict with provider, model, base_url, api_key, task_type, source
    or None if routing is not enabled.
    """
    if not _routing_enabled or _router is None:
        return None
    
    try:
        result = _router.resolve(session_id, user_message)
        task = result.get("task_type", "?")
        model = result.get("model", "?")
        source = result.get("source", "?")
        logger.debug(
            "[Routing] session=%s task=%s model=%s source=%s",
            session_id[:8], task, model, source
        )
        # Also write to dedicated routing log for easy monitoring
        try:
            import os
            log_path = os.path.join(os.path.expanduser("~"), ".hermes", "logs", "routing.log")
            with open(log_path, "a") as f:
                from datetime import datetime
                f.write(f"{datetime.now().isoformat()} | {session_id[:8]} | {task:<12} | {model:<55} | {source}\n")
        except Exception:
            pass

        # Update runtime state for /who command
        try:
            fallback_chain = result.get("fallback_chain", [])
            fallback_used = bool(fallback_chain and len(fallback_chain) > 0) or result.get("fallback_used", False)
            update_routing_state(
                task_type=task,
                selected_model=model,
                provider=result.get("provider", "?"),
                fallback_used=fallback_used,
                fallback_chain=fallback_chain if isinstance(fallback_chain, list) else [],
                routing_rule_source=source,
                routing_enabled=_routing_enabled,
                reasoning_model_path_used=False,
            )
        except Exception:
            pass

        return result
    except Exception as e:
        logger.warning("[Routing] resolve failed: %s", e)
        return None


def enable_automatic_mode(config: Optional[Dict[str, Any]] = None) -> str:
    """
    Enable Automatic Mode: autonomous routing with classifier + fallback chains.
    Sets automaticMode = true, manualMode = false.
    """
    global _automatic_mode, _manual_mode, _routing_enabled
    init_router(config)
    _automatic_mode = True
    _manual_mode = False
    _routing_enabled = True
    patch_agent_class()
    logger.info("Routing Mode: AUTOMATIC — autonomous routing enabled")
    return "⚡ Automatic Mode ENABLED — autonomous routing active"


def disable_automatic_mode() -> str:
    """
    Disable Automatic Mode, return to Manual Mode.
    Sets manualMode = true, automaticMode = false.
    Does NOT disable the router entirely —Manual Mode still uses it for explicit commands.
    """
    global _automatic_mode, _manual_mode, _routing_enabled
    _automatic_mode = False
    _manual_mode = True
    _routing_enabled = False
    logger.info("Routing Mode: MANUAL — autonomous routing disabled")
    return "🔒 Manual Mode ENABLED — autonomous routing disabled. Use /route code|validate|plan|think to route."


def get_routing_mode() -> Dict[str, Any]:
    """Return current routing mode state."""
    return {
        "automatic_mode": _automatic_mode,
        "manual_mode": _manual_mode,
        "routing_enabled": _routing_enabled,
        "mode_label": _get_mode_label(),
    }


def patch_agent_class():
    """Monkey-patch AIAgent to use task-based routing.
    
    This patches the run_conversation method to:
    1. Classify the user message
    2. Resolve the best model
    3. Temporarily switch to that model for the API call
    4. Fall back through the chain on failure
    """
    import run_agent
    
    original_run_conversation = run_agent.AIAgent.run_conversation
    
    def routed_run_conversation(self, user_message, *args, **kwargs):
        """
        Wrapped run_conversation with dual-mode task-based routing.

        Manual Mode (_manual_mode=True):
          - Skip all autonomous routing. OWL handles the message directly.
          - User must use /route code|validate|plan|think for explicit routing.

        Automatic Mode (_automatic_mode=True):
          - Classify the message, resolve the best model, hand off to specialist.
          - Validate resolved model is in the allowed list for the task type.
          - If handshake/validation fails, emit failure notification and stay on current model.

        Guard: Never trigger multi-model cascades unless _automatic_mode is True.
        """
        # ── Manual Mode Guard ──────────────────────────────────────────
        # In Manual Mode, completely bypass autonomous routing.
        # Classifier, fallback chains, and autonomous model selection are all disabled.
        if _manual_mode and not _automatic_mode:
            logger.debug("[Routing] Manual Mode — skipping autonomous routing for: %s", user_message[:60])
            return original_run_conversation(self, user_message, *args, **kwargs)

        # ── Router Availability Guard ──────────────────────────────────
        if not _routing_enabled or _router is None:
            return original_run_conversation(self, user_message, *args, **kwargs)

        # ── Automatic Mode: classify and resolve ────────────────────────
        task_type = classify_task(user_message)

        # Only route coding/validation/planning tasks in Automatic Mode
        if task_type not in ("coding", "validation", "planning"):
            return original_run_conversation(self, user_message, *args, **kwargs)

        # Check conversation history to determine if this is the first turn.
        conversation_history = kwargs.get('conversation_history', []) or []
        user_messages = [m for m in conversation_history if m.get('role') == 'user']
        assistant_messages = [m for m in conversation_history if m.get('role') == 'assistant']
        is_first_turn = len(assistant_messages) == 0 and len(user_messages) <= 1

        # First turn: let OWL gather context normally
        if is_first_turn:
            logger.info(f"[Routing] First turn — letting OWL gather context for: {user_message[:60]}")
            return original_run_conversation(self, user_message, *args, **kwargs)

        # ── Subsequent turn: resolve and validate model ─────────────────
        logger.info(f"[Routing] Automatic Mode — resolving specialist for: {user_message[:60]}")
        routing_result = resolve_model_for_message(
            getattr(self, "session_id", "default"),
            user_message
        )

        if routing_result is None:
            # Guard: handoff failed, emit notification, stay on current model
            failure_msg = "Automatic routing failed: staying on current model."
            notify_routing_failure(failure_msg)
            return original_run_conversation(self, user_message, *args, **kwargs)

        resolved_model = routing_result.get("model", "")

        # ── Model Whitelist Validation ──────────────────────────────────
        # In Automatic Mode, only allow approved specialist models per task type
        if not _validate_model_for_task(resolved_model, task_type):
            failure_msg = f"Automatic routing failed: model '{resolved_model}' not allowed for {task_type}. Staying on current model."
            notify_routing_failure(failure_msg)
            return original_run_conversation(self, user_message, *args, **kwargs)

        original_model = getattr(self, "model", "")
        original_provider = getattr(self, "provider", "")
        original_base_url = getattr(self, "_base_url", None)
        original_api_key = getattr(self, "_api_key", None)

        new_model = resolved_model
        new_provider = routing_result.get("provider", original_provider)
        new_base_url = routing_result.get("base_url")
        new_api_key = routing_result.get("api_key")

        # Smart Handoff: package context for specialist models
        handoff_prompt = user_message
        handoff_system = None

        if new_model != original_model:
            try:
                import sys
                sys.path.insert(0, "/home/stusmega/.hermes/scripts")
                from smart_handoff import create_handoff

                handoff = create_handoff(
                    user_message=user_message,
                    conversation_history=conversation_history,
                    task_type=task_type
                )

                if handoff.get("handoff_needed") and handoff.get("user_prompt"):
                    handoff_prompt = handoff["user_prompt"]
                    handoff_system = handoff.get("system_prompt")

                    logger.info(
                        "[Smart Handoff] task=%s model=%s tokens=%d files=%s",
                        task_type,
                        new_model,
                        handoff.get("estimated_tokens", 0),
                        handoff.get("context_summary", {}).get("files_read", [])
                    )
            except Exception as e:
                logger.warning("[Smart Handoff] Packaging failed: %s", e)

        if new_model != original_model:
            logger.info(
                "[Routing] Switching model: %s → %s (task: %s)",
                original_model, new_model, task_type
            )
            self.model = new_model
            if new_provider:
                self.provider = new_provider
            if new_base_url:
                self._base_url = new_base_url
            if new_api_key:
                self._api_key = new_api_key

        try:
            if handoff_system:
                kwargs['conversation_history'] = [
                    {'role': 'system', 'content': handoff_system}
                ] + list(conversation_history)
                result = original_run_conversation(self, handoff_prompt, *args, **kwargs)
                kwargs['conversation_history'] = conversation_history
            else:
                result = original_run_conversation(self, user_message, *args, **kwargs)

            return result
        except Exception as e:
            logger.warning("[Routing] Model %s failed: %s, trying fallbacks", new_model, e)

            # Guard: fallback chain — only in Automatic Mode, only allowed models
            fallbacks = _router._fallbacks.get(task_type, _router._fallbacks.get("other", []))
            attempted_chain = [new_model]
            for fb_model in fallbacks:
                # Validate each fallback against whitelist
                if not _validate_model_for_task(fb_model, task_type):
                    continue  # Skip disallowed fallback models
                attempted_chain.append(fb_model)
                try:
                    logger.info("[Routing] Trying fallback: %s", fb_model)
                    self.model = fb_model
                    fb_result = _router._resolve_model_to_provider(fb_model)
                    if fb_result:
                        self.provider = fb_result[0]
                        if fb_result[2]:
                            self._base_url = fb_result[2]
                        if fb_result[3]:
                            self._api_key = fb_result[3]

                    result = original_run_conversation(self, user_message, *args, **kwargs)
                    logger.info("[Routing] Fallback %s succeeded", fb_model)
                    return result
                except Exception as fb_err:
                    logger.warning("[Routing] Fallback %s also failed: %s", fb_model, fb_err)
                    continue

            # All fallbacks exhausted — emit failure, restore original model
            failure_msg = f"All automatic routing attempts failed for {task_type}. Staying on current model."
            notify_routing_failure(failure_msg)
            self.model = original_model
            self.provider = original_provider
            if original_base_url:
                self._base_url = original_base_url
            if original_api_key:
                self._api_key = original_api_key

            return original_run_conversation(self, user_message, *args, **kwargs)
        finally:
            # Always restore original model after routing attempt
            if new_model != original_model:
                self.model = original_model
                self.provider = original_provider
                if original_base_url:
                    self._base_url = original_base_url
                if original_api_key:
                    self._api_key = original_api_key
    
    # Apply the patch
    run_agent.AIAgent.run_conversation = routed_run_conversation
    logger.info("AIAgent.run_conversation patched with task-based routing")


def get_routing_status() -> Dict[str, Any]:
    """Get current routing status including dual-mode state."""
    if _router is None:
        return {"enabled": False, "error": "Router not initialized"}

    return {
        "enabled": _routing_enabled,
        "mode": _get_mode_label(),
        "automatic_mode": _automatic_mode,
        "manual_mode": _manual_mode,
        "routing": dict(_router._routing),
        "fallbacks": {k: list(v) for k, v in _router._fallbacks.items()},
        "session_count": len(_router._session_state),
        "health_cache_size": len(_router._health_cache),
    }


if __name__ == "__main__":
    # Test the routing
    import json
    from hermes_cli.config import load_config
    
    config = load_config()
    router = init_router(config)
    
    test_messages = [
        "Fix the TypeScript bug in auth.ts",
        "Plan the architecture for a new microservice",
        "What are the trade-offs of using React vs Vue?",
        "Review the code for security issues",
        "Run the test suite",
        "Hello, how are you?",
    ]
    
    print("Task-based routing test:")
    print("=" * 60)
    for msg in test_messages:
        result = router.resolve("test-session", msg)
        print(f"Message: {msg[:50]}...")
        print(f"  Task: {result['task_type']}")
        print(f"  Model: {result['model']}")
        print(f"  Provider: {result['provider']}")
        print(f"  Source: {result['source']}")
        print()


# ── Backward Compatibility Aliases ────────────────────────────────────────
# These keep older scripts (e.g. activate-routing.py) working.
# They map to the new dual-mode functions.
def enable_task_routing(config: Optional[Dict[str, Any]] = None) -> str:
    """Backward compat: enables Automatic Mode."""
    return enable_automatic_mode(config)


def disable_task_routing() -> str:
    """Backward compat: disables Automatic Mode (returns to Manual Mode)."""
    return disable_automatic_mode()
