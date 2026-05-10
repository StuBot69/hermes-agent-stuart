"""
Model health checker for Hermes Agent.

Background thread that periodically probes configured models and tracks
their health status. Used by TaskRouter to avoid routing to known-unhealthy
models.

Probes:
  - Local llama.cpp: GET http://localhost:11434/v1/models (fast, no auth)
  - OpenRouter: POST /v1/chat/completions with max_tokens=1 (lightweight)
  - Ollama: GET http://localhost:11434/api/tags

All probes are best-effort. Failures are logged but never raise.
The health cache is purely in-memory and resets on Hermes restart.

Usage:
    from agent.model_health import ModelHealthChecker

    checker = ModelHealthChecker(probe_interval_s=60)
    checker.start()
    # ... later ...
    if checker.is_healthy("qwen/qwen3-coder:free"):
        ...
    checker.stop()
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

# ── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_PROBE_INTERVAL_S = 60
DEFAULT_PROBE_TIMEOUT_S = 10
DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_LLAMACPP_URL = "http://localhost:11434/v1/models"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/tags"


class ModelHealthChecker:
    """Background health checker for configured models.

    Args:
        probe_interval_s: Seconds between probe rounds (default 60).
        probe_timeout_s: Timeout per individual probe request (default 10).
        openrouter_url: OpenRouter chat completions endpoint.
        llamacpp_url: llama.cpp models endpoint.
        ollama_url: Ollama tags endpoint.
    """

    def __init__(
        self,
        probe_interval_s: int = DEFAULT_PROBE_INTERVAL_S,
        probe_timeout_s: int = DEFAULT_PROBE_TIMEOUT_S,
        openrouter_url: str = DEFAULT_OPENROUTER_URL,
        llamacpp_url: str = DEFAULT_LLAMACPP_URL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
    ):
        self._probe_interval_s = probe_interval_s
        self._probe_timeout_s = probe_timeout_s
        self._openrouter_url = openrouter_url
        self._llamacpp_url = llamacpp_url
        self._ollama_url = ollama_url

        # Health cache: model_id → {"healthy": bool, "latency_ms": float, "last_checked": float, "error": str}
        self._health: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background probe thread."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Health checker already running")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._probe_loop, daemon=True, name="model-health")
        self._thread.start()
        logger.info("Model health checker started (interval=%ds)", self._probe_interval_s)

    def stop(self) -> None:
        """Stop the background probe thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        logger.info("Model health checker stopped")

    # ── Public API ────────────────────────────────────────────────────────

    def is_healthy(self, model_id: str) -> bool:
        """Check if a model is healthy. Unknown models are assumed healthy."""
        with self._lock:
            info = self._health.get(model_id)
        if info is None:
            return True
        return info.get("healthy", True)

    def get_latency_ms(self, model_id: str) -> float:
        """Get last known latency in ms. Returns 0.0 if unknown."""
        with self._lock:
            info = self._health.get(model_id)
        if info is None:
            return 0.0
        return info.get("latency_ms", 0.0)

    def get_health(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get full health info for a model, or None if never probed."""
        with self._lock:
            info = self._health.get(model_id)
        return dict(info) if info else None

    def get_all_health(self) -> Dict[str, Dict[str, Any]]:
        """Return copy of entire health cache."""
        with self._lock:
            return {k: dict(v) for k, v in self._health.items()}

    def probe_now(self, model_id: str) -> bool:
        """Probe a single model immediately (blocking). Returns healthy bool."""
        result = self._probe_model(model_id)
        with self._lock:
            self._health[model_id] = result
        return result["healthy"]

    def register_models(self, model_ids: List[str]) -> None:
        """Register models to be probed. Does not start probing — call start()."""
        with self._lock:
            for mid in model_ids:
                if mid not in self._health:
                    self._health[mid] = {
                        "healthy": True,  # Assume healthy until probed
                        "latency_ms": 0.0,
                        "last_checked": 0.0,
                        "error": "",
                    }

    def update_external(self, model_id: str, healthy: bool, latency_ms: float = 0.0, error: str = "") -> None:
        """Update health from external source (e.g. error_classifier in run_agent)."""
        with self._lock:
            self._health[model_id] = {
                "healthy": healthy,
                "latency_ms": latency_ms,
                "last_checked": time.time(),
                "error": error,
            }

    # ── Probe loop ────────────────────────────────────────────────────────

    def _probe_loop(self) -> None:
        """Background thread: probe all registered models at interval."""
        # Initial probe after a short delay
        time.sleep(2)
        self._probe_all()

        while not self._stop_event.is_set():
            # Wait for interval or stop signal
            if self._stop_event.wait(timeout=self._probe_interval_s):
                break
            self._probe_all()

    def _probe_all(self) -> None:
        """Probe all registered models."""
        with self._lock:
            model_ids = list(self._health.keys())

        for mid in model_ids:
            if self._stop_event.is_set():
                break
            try:
                result = self._probe_model(mid)
                with self._lock:
                    self._health[mid] = result
            except Exception as exc:
                logger.debug("Probe failed for %s: %s", mid, exc)
                with self._lock:
                    self._health[mid] = {
                        "healthy": False,
                        "latency_ms": 0.0,
                        "last_checked": time.time(),
                        "error": str(exc)[:200],
                    }

    # ── Individual probe logic ───────────────────────────────────────────

    def _probe_model(self, model_id: str) -> Dict[str, Any]:
        """Probe a single model. Returns health dict.

        Strategy:
        - If model contains "/" and looks like an OpenRouter model → probe OpenRouter
        - If model is a known local model → probe llama.cpp / Ollama
        - Otherwise → try OpenRouter first, then local
        """
        start = time.time()
        error = ""
        healthy = False

        try:
            if self._is_openrouter_model(model_id):
                healthy, error = self._probe_openrouter(model_id)
            elif self._is_local_model(model_id):
                healthy, error = self._probe_local()
            else:
                # Try OpenRouter first, then local
                healthy, error = self._probe_openrouter(model_id)
                if not healthy:
                    healthy, error = self._probe_local()
        except Exception as exc:
            error = str(exc)[:200]

        latency_ms = (time.time() - start) * 1000

        return {
            "healthy": healthy,
            "latency_ms": round(latency_ms, 1),
            "last_checked": time.time(),
            "error": error,
        }

    def _is_openrouter_model(self, model_id: str) -> bool:
        """Heuristic: OpenRouter models typically have a provider/model format."""
        if model_id.startswith("openrouter/"):
            return True
        # Models with "/" that look like provider/model
        if "/" in model_id and not model_id.startswith("http"):
            provider = model_id.split("/")[0].lower()
            # Common OpenRouter provider prefixes
            or_providers = {"qwen", "openai", "anthropic", "google", "meta-llama",
                           "deepseek", "mistralai", "nvidia", "inclusionai",
                           "poolside", "xai", "cohere"}
            if provider in or_providers:
                return True
        return False

    def _is_local_model(self, model_id: str) -> bool:
        """Heuristic: local models typically don't have provider prefixes."""
        if model_id.startswith("http"):
            return False
        if "/" not in model_id:
            return True
        # Check if it's a known local model name
        local_indicators = [".gguf", "instruct", "chat", "coder", "qwen", "llama"]
        return any(ind in model_id.lower() for ind in local_indicators) and not self._is_openrouter_model(model_id)

    def _probe_openrouter(self, model_id: str) -> Tuple[bool, str]:
        """Probe OpenRouter with a minimal completion request."""
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            return False, "OPENROUTER_API_KEY not set"

        # Strip provider prefix if present
        if model_id.startswith("openrouter/"):
            model_id = model_id[len("openrouter/"):]

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        }

        try:
            resp = requests.post(
                self._openrouter_url,
                headers=headers,
                json=payload,
                timeout=self._probe_timeout_s,
            )
            if resp.status_code == 200:
                return True, ""
            # 401/403 = auth issue, model might still be reachable
            if resp.status_code in (401, 403):
                return False, f"Auth error {resp.status_code}"
            # 404 = model not found
            if resp.status_code == 404:
                return False, f"Model not found (404)"
            # 429 = rate limited, but model is healthy
            if resp.status_code == 429:
                return True, "Rate limited (429)"
            # 5xx = server error, might be transient
            if resp.status_code >= 500:
                return False, f"Server error {resp.status_code}"
            return False, f"HTTP {resp.status_code}: {resp.text[:100]}"
        except requests.exceptions.Timeout:
            return False, "Timeout"
        except requests.exceptions.ConnectionError:
            return False, "Connection refused"
        except Exception as exc:
            return False, str(exc)[:200]

    def _probe_local(self) -> Tuple[bool, str]:
        """Probe local llama.cpp / Ollama."""
        # Try llama.cpp first (OpenAI-compatible /v1/models)
        try:
            resp = requests.get(
                self._llamacpp_url,
                timeout=min(self._probe_timeout_s, 5),
            )
            if resp.status_code == 200:
                return True, ""
        except Exception:
            pass

        # Try Ollama (/api/tags)
        try:
            resp = requests.get(
                self._ollama_url,
                timeout=min(self._probe_timeout_s, 5),
            )
            if resp.status_code == 200:
                return True, ""
        except Exception:
            pass

        return False, "No local LLM server reachable (tried llama.cpp and Ollama)"
