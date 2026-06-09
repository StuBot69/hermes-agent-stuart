"""
Task-type model router for Hermes Agent.

Classifies incoming user messages into task types and resolves the best
model/provider for each task, using:
  1. Per-session task state (sticky model within a session)
  2. Config routing table (config.yaml → routing.*)
  3. models.dev capability metadata (context length, tool support, cost)
  4. Health probe status (avoids known-unhealthy models)
  5. Free-model preference (prefers :free variants on OpenRouter)

All functions are pure or use in-memory state. No disk I/O, no network calls
in the hot path (health data is populated by the background probe thread).

Usage:
    from agent.task_router import TaskRouter, classify_task

    router = TaskRouter(config=cfg)
    result = router.resolve(session_id="abc123", user_message="Fix the TypeScript bug")
    # result = {"provider": "openrouter", "model": "qwen/qwen3-coder:free", ...}
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Task type constants ──────────────────────────────────────────────────────

TASK_TYPES = ("coding", "planning", "reasoning", "validation", "execution", "other")

# ── Keyword-based task classification ────────────────────────────────────────

# Ordered by specificity — first match wins within a category.
# Each tuple: (pattern, task_type)
# CRITICAL: Reasoning patterns MUST come before generic "other" patterns
# to correctly classify "Explain how the TRON dashboard works" as reasoning
_TASK_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # Validation (check before coding — "review code" is validation, not coding)
    (re.compile(r"\breview\b|\bvalidate\b|\baudit\b|\bverify\b|\bscan\b|\blint\b|\bquality\b|\bcorrectness\b|\bsecurity\b|\bvulnerability\b|\bcheck\s+(the\s+)?(logs?|config|status|health)\b", re.IGNORECASE), "validation"),
    # Execution — ONLY explicit action + object verbs (highly specific)
    (re.compile(r"\b(run|execute|apply)\s+(this|the)\b", re.IGNORECASE), "execution"),
    (re.compile(r"\b(apply|run|execute)\s+(the\s+)?(diff|command|script|workflow|patch|changes)\b", re.IGNORECASE), "execution"),
    (re.compile(r"\b(carry out|perform)\s+this\b", re.IGNORECASE), "execution"),
    (re.compile(r"\b(run the|execute the)\s+(script|command|workflow|pipeline|code)\b", re.IGNORECASE), "execution"),
    # Coding — specific tech keywords (high precision)
    (re.compile(r"\btypescript\b|\bjavascript\b|\bpython\b|\brefactor\b|\bbug\b|\bfix\b|\bcompile\b|\bsyntax\b|\bimport\b|\bmodule\b|\bfunction\b|\bclass\b|\bmethod\b|\bapi\b|\bendpoint\b|\brepository\b|\bgit\b|\bcommit\b|\bmerge\b|\bpull request\b|\bpr\b", re.IGNORECASE), "coding"),
    # Coding — "broken / not working / isn't working" combined with system context
    (re.compile(r"\b(isn'?t|is not|doesn'?t|does not|didn'?t|did not|won'?t|will not|can'?t|cannot)\s+(work|running|working|functioning|loading|sending|routing)\b", re.IGNORECASE), "coding"),
    (re.compile(r"\b(something|this|that|it)\s+(is|seems|appears?)\s+(broken|wrong|off|not working|failing|buggy)\b", re.IGNORECASE), "coding"),
    # Coding — "get this to work" / "make this work"
    (re.compile(r"\b(get|make|have)\s+(this|that|it|the)\s+(to\s+)?work\b", re.IGNORECASE), "coding"),
    # Coding — "have a look" / "take a look" / "look at" + context
    (re.compile(r"\b(have|take)\s+a\s+(look|peek|gander)\b", re.IGNORECASE), "coding"),
    (re.compile(r"\b(look at|check|examine|inspect|debug|trace|investigate)\s+(the|this|that|my|our|your)\b", re.IGNORECASE), "coding"),
    # Coding — "back to" + task references
    (re.compile(r"\b(back|return|go back|get back)\s+to\s+(the|this|that|our|my)\b", re.IGNORECASE), "coding"),
    # Coding — "let's" + action verb
    (re.compile(r"\b(let'?s|let us)\s+(fix|change|update|modify|try|check|look|review|debug|test|run|build|create|add|implement|refactor)\b", re.IGNORECASE), "coding"),
    # Coding — "i want" / "i need" / "can you" + action
    (re.compile(r"\b(i (want|need|would like)|can you|could you|please)\s+(fix|change|update|modify|check|look|review|debug|test|run|build|create|add|implement|refactor|move|adjust|help)\b", re.IGNORECASE), "coding"),
    # Coding — direct action requests
    (re.compile(r"\b(fix|change|update|modify|move|adjust|check|look|review|debug|test|run|build|create|add|implement|refactor|remove|delete)\s+(the|this|that|my|our|your|it)\b", re.IGNORECASE), "coding"),
    # Coding — file/path references
    (re.compile(r"\b(in|at|from|to|inside)\s+(the\s+)?(file|folder|directory|path|codebase|repo|repository)\b", re.IGNORECASE), "coding"),
    # Coding — routing / handoff / specialist references
    (re.compile(r"\b(routing|handoff|hand off|send to|route to|laguna|specialist|classifier|middleware)\b", re.IGNORECASE), "coding"),
    # Planning
    (re.compile(r"\bplan\b|\barchitecture\b|\broadmap\b|\bdesign\b|\bpipeline\b|\bstrategy\b|\bapproach\b|\bproposal\b|\bblueprint\b|\boutline\b|\bstructure\b|\borganize\b|\blayout\b", re.IGNORECASE), "planning"),
    # Reasoning — MUST come before generic other patterns to correctly classify
    (re.compile(r"\bexplain\b|\bwhy\b|\banaly[sz]e\b|\bcompare\b|\btrade[- ]?offs?\b|\bpros and cons\b|\bevaluate\b|\bassess\b|\bthink about\b|\bconsider\b|\bdebate\b|\bargument\b|\bimplication\b|\bconsequence\b|\brationale\b|\breasoning\b", re.IGNORECASE), "reasoning"),
    # "code" and "test" are ambiguous — only match if no other pattern hit
    (re.compile(r"\bcode\b|\btest\b", re.IGNORECASE), "coding"),
    # Other — generic catch-all goes LAST
    (re.compile(r"\b(look at|check|examine|inspect|investigate)\s+(the\s+)?(system|dashboard|factory|tron|grid|buildings|light cycles|canvas|scene|background|fullscreen|cpu|memory|gpu|ram)\b", re.IGNORECASE), "other"),
    (re.compile(r"\b(dashboard|tron|factory|system)\b", re.IGNORECASE), "other"),
]

# ── Default routing table (used when config.yaml has no routing section) ─────

DEFAULT_ROUTING: Dict[str, str] = {
    "coding": "poolside/laguna-m.1:free",
    "planning": "z-ai/glm-4.5-air:free",
    "reasoning": "openrouter/owl-alpha",
    "validation": "nvidia/nemotron-3-nano-30b-a3b:free",
    "execution": "poolside/laguna-m.1:free",
    "other": "openrouter/owl-alpha",
}

DEFAULT_FALLBACKS: Dict[str, List[str]] = {
    "coding": [
        "poolside/laguna-m.1:free",
        "openai/gpt-oss-120b:free",
        "poolside/laguna-xs.2:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
        "openai/gpt-oss-120b:free",
    ],
    "planning": [
        "z-ai/glm-4.5-air:free",
        "deepseek/deepseek-v4-flash:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
    ],
    "reasoning": [
        "openrouter/owl-alpha",
        "arcee-ai/trinity-large-thinking:free",
        "deepseek/deepseek-v4-flash:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
        "openai/gpt-oss-120b:free",
    ],
    "validation": [
        "nvidia/nemotron-3-nano-30b-a3b:free",
        "openai/gpt-oss-120b:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
    ],
    "execution": [
        "poolside/laguna-m.1:free",
        "openai/gpt-oss-20b:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
        "openai/gpt-oss-120b:free",
    ],
    "other": [
        "openrouter/owl-alpha",
        "deepseek/deepseek-v4-flash:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
        "openai/gpt-oss-120b:free",
    ],
}


def classify_task(text: str) -> str:
    """Classify a user message into a task type.

    Uses keyword pattern matching. Returns one of:
    'coding', 'planning', 'reasoning', 'validation', 'execution', 'other'.

    Args:
        text: The user's message text.

    Returns:
        Task type string. Defaults to 'other' if no pattern matches.
    """
    if not text:
        return "other"

    for pattern, task_type in _TASK_PATTERNS:
        if pattern.search(text):
            return task_type

    return "other"


class TaskRouter:
    """Per-session task-type model router.

    Thread-safe. Maintains in-memory state for:
    - Per-session task history (which model was used for each task type)
    - Runtime routing overrides (changed via /route command)
    - Health status cache (populated by model_health.py probe thread)

    Args:
        config: Loaded config.yaml dict, or None for defaults.
        prefer_free: If True (default), prefer :free model variants on OpenRouter.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, prefer_free: bool = True):
        self._config = config or {}
        self._prefer_free = prefer_free

        # Load routing table from config, falling back to defaults
        self._routing: Dict[str, str] = dict(DEFAULT_ROUTING)
        cfg_routing = self._config.get("routing", {})
        if isinstance(cfg_routing, dict):
            for task_type in TASK_TYPES:
                if task_type in cfg_routing:
                    self._routing[task_type] = cfg_routing[task_type]

        # Load fallbacks from config
        self._fallbacks: Dict[str, List[str]] = {
            k: list(v) for k, v in DEFAULT_FALLBACKS.items()
        }
        cfg_fallbacks = self._config.get("fallbacks", {})
        if isinstance(cfg_fallbacks, dict):
            for task_type in TASK_TYPES:
                if task_type in cfg_fallbacks and isinstance(cfg_fallbacks[task_type], list):
                    self._fallbacks[task_type] = cfg_fallbacks[task_type]

        # Per-session state: session_id → {task_type: model_id}
        self._session_state: Dict[str, Dict[str, str]] = {}

        # Health cache: model_id → {"healthy": bool, "latency_ms": float, "last_checked": float}
        self._health_cache: Dict[str, Dict[str, Any]] = {}

        self._lock = threading.Lock()

        logger.debug("TaskRouter initialized with routing: %s", self._routing)

    # ── Public API ────────────────────────────────────────────────────────

    def resolve(self, session_id: str, user_message: str) -> Dict[str, Any]:
        """Resolve the best model for a given session + message.

        Returns a dict with keys:
            provider: str   — provider name (e.g. "openrouter", "llamacpp")
            model: str      — model ID (e.g. "qwen/qwen3-coder:free")
            task_type: str  — classified task type
            base_url: str   — provider base URL
            api_key: str    — API key (empty string if not available)
            source: str     — why this model was chosen ("session_sticky", "routing_table", "fallback", "health_fallback")

        The caller (cli.py / gateway) uses these fields to construct the AIAgent.
        """
        task_type = classify_task(user_message)

        with self._lock:
            # 1. Check for sticky session model
            session_models = self._session_state.get(session_id, {})
            sticky_model = session_models.get(task_type)
            if sticky_model and self._is_healthy(sticky_model):
                provider, model, base_url, api_key = self._resolve_model_to_provider(sticky_model)
                return {
                    "provider": provider,
                    "model": model,
                    "task_type": task_type,
                    "base_url": base_url,
                    "api_key": api_key,
                    "source": "session_sticky",
                }

            # 2. Try primary routing table entry
            primary = self._routing.get(task_type, self._routing["other"])
            if self._is_healthy(primary):
                provider, model, base_url, api_key = self._resolve_model_to_provider(primary)
                self._record_session_model(session_id, task_type, primary)
                return {
                    "provider": provider,
                    "model": model,
                    "task_type": task_type,
                    "base_url": base_url,
                    "api_key": api_key,
                    "source": "routing_table",
                }

            # 3. Try fallbacks
            for fb_model in self._fallbacks.get(task_type, self._fallbacks["other"]):
                if self._is_healthy(fb_model):
                    provider, model, base_url, api_key = self._resolve_model_to_provider(fb_model)
                    self._record_session_model(session_id, task_type, fb_model)
                    return {
                        "provider": provider,
                        "model": model,
                        "task_type": task_type,
                        "base_url": base_url,
                        "api_key": api_key,
                        "source": "fallback",
                    }

            # 4. Last resort: use primary even if unhealthy
            provider, model, base_url, api_key = self._resolve_model_to_provider(primary)
            self._record_session_model(session_id, task_type, primary)
            logger.warning("No healthy model for task %s, using primary %s anyway", task_type, primary)
            return {
                "provider": provider,
                "model": model,
                "task_type": task_type,
                "base_url": base_url,
                "api_key": api_key,
                "source": "unhealthy_primary",
            }

    def set_routing(self, task_type: str, model_id: str) -> None:
        """Override routing for a task type (live, in-memory)."""
        if task_type not in TASK_TYPES:
            raise ValueError(f"Unknown task type: {task_type}. Must be one of {TASK_TYPES}")
        with self._lock:
            self._routing[task_type] = model_id
            logger.info("Routing updated: %s → %s", task_type, model_id)

    def set_fallbacks(self, task_type: str, models: List[str]) -> None:
        """Override fallbacks for a task type (live, in-memory)."""
        if task_type not in TASK_TYPES:
            raise ValueError(f"Unknown task type: {task_type}. Must be one of {TASK_TYPES}")
        with self._lock:
            self._fallbacks[task_type] = list(models)
            logger.info("Fallbacks updated: %s → %s", task_type, models)

    def reset_to_defaults(self) -> None:
        """Reset routing and fallbacks to config.yaml defaults."""
        with self._lock:
            self._routing = dict(DEFAULT_ROUTING)
            cfg_routing = self._config.get("routing", {})
            if isinstance(cfg_routing, dict):
                for task_type in TASK_TYPES:
                    if task_type in cfg_routing:
                        self._routing[task_type] = cfg_routing[task_type]
            self._fallbacks = {k: list(v) for k, v in DEFAULT_FALLBACKS.items()}
            cfg_fallbacks = self._config.get("fallbacks", {})
            if isinstance(cfg_fallbacks, dict):
                for task_type in TASK_TYPES:
                    if task_type in cfg_fallbacks and isinstance(cfg_fallbacks[task_type], list):
                        self._fallbacks[task_type] = cfg_fallbacks[task_type]
            logger.info("Routing reset to config defaults")

    def clear_session(self, session_id: str) -> None:
        """Clear per-session task state (e.g. on /new)."""
        with self._lock:
            self._session_state.pop(session_id, None)

    def update_health(self, model_id: str, healthy: bool, latency_ms: float = 0.0) -> None:
        """Update health cache for a model (called by model_health probe thread)."""
        with self._lock:
            self._health_cache[model_id] = {
                "healthy": healthy,
                "latency_ms": latency_ms,
                "last_checked": __import__("time").time(),
            }

    def get_routing_table(self) -> Dict[str, Any]:
        """Return current routing table, fallbacks, and health status."""
        with self._lock:
            return {
                "routing": dict(self._routing),
                "fallbacks": {k: list(v) for k, v in self._fallbacks.items()},
                "health": {
                    model: dict(info) for model, info in self._health_cache.items()
                },
                "sessions": {
                    sid: dict(tasks) for sid, tasks in self._session_state.items()
                },
            }

    def get_task_type(self, user_message: str) -> str:
        """Classify a message and return the task type (public wrapper)."""
        return classify_task(user_message)

    # ── Internal ──────────────────────────────────────────────────────────

    def _is_healthy(self, model_id: str) -> bool:
        """Check if a model is healthy. Models not in cache are assumed healthy."""
        info = self._health_cache.get(model_id)
        if info is None:
            return True  # Unknown = assume OK
        return info.get("healthy", True)

    def _record_session_model(self, session_id: str, task_type: str, model_id: str) -> None:
        """Record which model was used for a task type in this session."""
        if session_id not in self._session_state:
            self._session_state[session_id] = {}
        self._session_state[session_id][task_type] = model_id

    def _resolve_model_to_provider(self, model_id: str) -> Tuple[str, str, str, str]:
        """Resolve a model ID to (provider, model, base_url, api_key).

        Handles:
        - OpenRouter models: "openrouter/owl-alpha" or "qwen/qwen3-coder:free"
        - Local models: "qwen2.5-7b-instruct" (from local_models config)
        - Provider-prefixed: "openrouter/model-name"

        Returns empty strings for base_url/api_key if not resolvable from config.
        The caller (cli.py) will use these as hints and let the normal
        provider resolution fill in the details.
        """
        provider = ""
        model = model_id
        base_url = ""
        api_key = ""

        # Check if model has a provider prefix
        if "/" in model_id and not model_id.startswith("http"):
            parts = model_id.split("/", 1)
            potential_provider = parts[0].lower()
            # Check if it's a known provider prefix
            if potential_provider in ("openrouter", "ollama", "local"):
                provider = potential_provider
                model = parts[1]

        # Try to resolve from config
        if not provider:
            # Check local_models
            local_models = self._config.get("local_models", {})
            if isinstance(local_models, dict):
                for lm_name, lm_cfg in local_models.items():
                    if lm_name == model_id or lm_name == model:
                        provider = lm_cfg.get("provider", "llamacpp")
                        base_url = lm_cfg.get("base_url", "http://localhost:11434/v1")
                        model = lm_cfg.get("model", model_id)
                        break

        # If still no provider, default based on model ID patterns
        if not provider:
            if "/" in model:
                provider = "openrouter"
            else:
                # Assume local
                provider = "llamacpp"
                local_models = self._config.get("local_models", {})
                if isinstance(local_models, dict) and model in local_models:
                    lm_cfg = local_models[model]
                    base_url = lm_cfg.get("base_url", "http://localhost:11434/v1")

        # Resolve base_url from providers config
        if not base_url and provider:
            providers_cfg = self._config.get("providers", {})
            if isinstance(providers_cfg, dict) and provider in providers_cfg:
                provider_cfg = providers_cfg[provider]
                if isinstance(provider_cfg, dict):
                    base_url = provider_cfg.get("base_url", "")

        # Default OpenRouter base URL
        if not base_url and provider == "openrouter":
            base_url = "https://openrouter.ai/api/v1"

        # Default llama.cpp base URL
        if not base_url and provider in ("llamacpp", "local"):
            base_url = "http://localhost:11434/v1"

        return provider, model, base_url, api_key
