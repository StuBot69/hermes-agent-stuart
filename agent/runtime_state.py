"""
RUNTIME STATE — Universal last-call metadata tracker.

Thread-safe singleton that stores the most recent request metadata:
routing decisions, provider call metrics, health probes.

This module is completely model/provider/routing-table AGNOSTIC.
It stores whatever the last call produced — no hardcoded names anywhere.

Design:
  - Single in-memory dict updated via hooks
  - Never blocks or slows down normal requests (fire-and-forget writes)
  - Thread-safe via Lock
  - Graceful degradation: missing fields show as "n/a"
  - Works whether routing is ON, OFF, or unavailable
  - Works whether reasoning_model path was used

Consumers:
  - /who CLI command reads state
  - /who gateway command reads state (same module)
  - Dashboard can poll via the same module
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ── Data Structures ─────────────────────────────────────────────────────────

class LastRoutingDecision:
    """Immutable snapshot of the last routing decision."""
    __slots__ = (
        "task_type", "selected_model", "provider", "fallback_used",
        "fallback_chain", "routing_rule_source", "timestamp",
        "routing_enabled", "reasoning_model_path_used",
    )

    def __init__(
        self,
        task_type: str = "n/a",
        selected_model: str = "n/a",
        provider: str = "n/a",
        fallback_used: bool = False,
        fallback_chain: Optional[List[str]] = None,
        routing_rule_source: str = "n/a",
        timestamp: float = 0.0,
        routing_enabled: bool = False,
        reasoning_model_path_used: bool = False,
    ):
        self.task_type = task_type
        self.selected_model = selected_model
        self.provider = provider
        self.fallback_used = fallback_used
        self.fallback_chain = fallback_chain or []
        self.routing_rule_source = routing_rule_source
        self.timestamp = timestamp or time.time()
        self.routing_enabled = routing_enabled
        self.reasoning_model_path_used = reasoning_model_path_used


class LastProviderCall:
    """Immutable snapshot of the last provider API call."""
    __slots__ = (
        "model", "provider", "ttft_ms", "context_length",
        "response_length", "timestamp", "success", "error",
    )

    def __init__(
        self,
        model: str = "n/a",
        provider: str = "n/a",
        ttft_ms: Optional[float] = None,
        context_length: int = 0,
        response_length: int = 0,
        timestamp: float = 0.0,
        success: bool = True,
        error: Optional[str] = None,
    ):
        self.model = model
        self.provider = provider
        self.ttft_ms = ttft_ms
        self.context_length = context_length
        self.response_length = response_length
        self.timestamp = timestamp or time.time()
        self.success = success
        self.error = error


class LastHealthProbe:
    """Snapshot of the last health probe result."""
    __slots__ = ("model", "status", "latency_ms", "timestamp", "error")

    def __init__(
        self,
        model: str = "n/a",
        status: str = "unknown",
        latency_ms: Optional[float] = None,
        timestamp: float = 0.0,
        error: Optional[str] = None,
    ):
        self.model = model
        self.status = status
        self.latency_ms = latency_ms
        self.timestamp = timestamp or time.time()
        self.error = error


# ── Runtime State Singleton ────────────────────────────────────────────────

class RuntimeState:
    """Thread-safe singleton that stores the last-call metadata.

    Uses a simple dict approach — no persistence, no blocking.
    Provider wrappers and routing hooks call ``update_*()`` methods.
    The ``/who`` command calls ``format_who_output()``.
    """

    _instance: Optional[RuntimeState] = None
    _lock = threading.Lock()

    def __new__(cls) -> RuntimeState:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init_state()
        return cls._instance

    def _init_state(self) -> None:
        """Initialise all state fields to safe defaults."""
        self._data_lock = threading.Lock()
        self._last_routing: Optional[LastRoutingDecision] = None
        self._last_provider_call: Optional[LastProviderCall] = None
        self._last_health_probe: Optional[LastHealthProbe] = None
        self._routing_decisions: List[LastRoutingDecision] = []  # circular buffer
        self._max_history = 50
        self._routing_enabled_global: bool = False
        self._reasoning_model_configured: bool = False

    # ── Update methods (called by hooks, never block the caller) ────────

    def update_routing(self, decision: LastRoutingDecision) -> None:
        """Record the last routing decision. Fire-and-forget, never raises."""
        try:
            with self._data_lock:
                self._last_routing = decision
                self._routing_enabled_global = decision.routing_enabled
                self._reasoning_model_configured = decision.reasoning_model_path_used
                self._routing_decisions.append(decision)
                if len(self._routing_decisions) > self._max_history:
                    self._routing_decisions.pop(0)
        except Exception as exc:
            logger.debug("RuntimeState.update_routing failed: %s", exc)

    def update_provider_call(self, call: LastProviderCall) -> None:
        """Record the last provider API call. Fire-and-forget, never raises."""
        try:
            with self._data_lock:
                self._last_provider_call = call
        except Exception as exc:
            logger.debug("RuntimeState.update_provider_call failed: %s", exc)

    def update_health_probe(self, probe: LastHealthProbe) -> None:
        """Record the last health probe result. Fire-and-forget, never raises."""
        try:
            with self._data_lock:
                self._last_health_probe = probe
        except Exception as exc:
            logger.debug("RuntimeState.update_health_probe failed: %s", exc)

    # ── Accessors (thread-safe reads) ───────────────────────────────────

    def get_last_routing(self) -> Optional[LastRoutingDecision]:
        with self._data_lock:
            return self._last_routing

    def get_last_provider_call(self) -> Optional[LastProviderCall]:
        with self._data_lock:
            return self._last_provider_call

    def get_last_health_probe(self) -> Optional[LastHealthProbe]:
        with self._data_lock:
            return self._last_health_probe

    def get_routing_history(self, n: int = 5) -> List[LastRoutingDecision]:
        with self._data_lock:
            return list(self._routing_decisions[-n:])

    def is_routing_enabled(self) -> bool:
        with self._data_lock:
            return self._routing_enabled_global

    def is_reasoning_model_configured(self) -> bool:
        with self._data_lock:
            return self._reasoning_model_configured

    # ── Format /who output ──────────────────────────────────────────────

    def format_who_output(self) -> str:
        """Produce the human-readable /who output.

        Every field introspects runtime state at call time.
        No hardcoded model names, no provider assumptions.
        Missing data shows as 'n/a'.
        """
        routing = self.get_last_routing()
        provider = self.get_last_provider_call()
        health = self.get_last_health_probe()

        lines: List[str] = []
        lines.append("")
        lines.append("┌────────────────── WHO ──────────────────┐")
        lines.append("")

        # ── Task & Model ───────────────────────────────────────────────
        lines.append(f"  Last Task:              {self._val(routing, 'task_type')}")
        lines.append(f"  Selected Model:         {self._val(routing, 'selected_model', provider, 'model')}")
        lines.append(f"  Provider:               {self._val(routing, 'provider', provider, 'provider')}")

        # ── Routing Info ────────────────────────────────────────────────
        fallback_used = routing.fallback_used if routing else False
        fallback_str = "yes" if fallback_used else "no"
        lines.append(f"  Fallback Used:          {fallback_str}")

        fallback_chain = routing.fallback_chain if routing else []
        chain_str = " → ".join(fallback_chain) if fallback_chain else "none"
        lines.append(f"  Fallback Chain:         {chain_str}")

        lines.append(f"  Routing Rule Source:    {self._val(routing, 'routing_rule_source')}")

        # ── Provider Metrics ────────────────────────────────────────────
        ttft = provider.ttft_ms if provider and provider.ttft_ms is not None else None
        ttft_str = f"{ttft:.0f}ms" if ttft is not None else "n/a"
        lines.append(f"  Time to First Token:    {ttft_str}")

        ctx_len = provider.context_length if provider else 0
        lines.append(f"  Context Length:         {ctx_len:,} tokens" if ctx_len > 0 else "  Context Length:         n/a")

        resp_len = provider.response_length if provider else 0
        lines.append(f"  Response Length:        {resp_len:,} tokens" if resp_len > 0 else "  Response Length:       n/a")

        # ── Health ──────────────────────────────────────────────────────
        health_status = health.status if health else "unknown"
        health_latency = health.latency_ms if health else None
        health_str = health_status
        if health_latency is not None:
            health_str += f" ({health_latency:.0f}ms)"
        if health and health.error:
            health_str += f" — {health.error}"
        lines.append(f"  Health Status:          {health_str}")

        # ── System State ────────────────────────────────────────────────
        routing_on = self.is_routing_enabled()
        reasoning_on = self.is_reasoning_model_configured()
        lines.append(f"  Routing Enabled:        {'yes' if routing_on else 'no'}")
        lines.append(f"  Reasoning Model Path:   {'yes' if reasoning_on else 'no'}")

        # ── Last Request Timestamp ───────────────────────────────────────
        ts = routing.timestamp if routing else (provider.timestamp if provider else 0)
        if ts > 0:
            from datetime import datetime
            dt = datetime.fromtimestamp(ts)
            lines.append(f"  Last Request:           {dt.strftime('%H:%M:%S')}")

        # ── Error State ─────────────────────────────────────────────────
        if provider and not provider.success:
            lines.append(f"  Last Request Status:    FAILED — {provider.error or 'unknown error'}")
        elif provider and provider.success:
            lines.append(f"  Last Request Status:    OK")

        # ── Routing History Summary ──────────────────────────────────────
        history = self.get_routing_history(5)
        if history:
            lines.append("")
            lines.append("  Recent Routing Decisions:")
            for i, h in enumerate(history):
                fb = " [FALLBACK]" if h.fallback_used else ""
                lines.append(
                    f"    {i+1}. {h.task_type:<14} → {h.selected_model:<40} "
                    f"({h.provider}){fb}"
                )

        lines.append("")
        lines.append("└────────────────────────────────────────────┘")
        lines.append("")

        return "\n".join(lines)

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _val(*objs: Any, attr: str = "") -> str:
        """Get attribute from first object that has it and it's non-empty."""
        for obj in objs:
            if obj is None:
                continue
            val = getattr(obj, attr, None) if hasattr(obj, attr) else obj.get(attr) if isinstance(obj, dict) else None
            if val is not None and val != "" and val != "n/a":
                return str(val)
        return "n/a"


# ── Module-level helper (convenience for hooks) ────────────────────────────

def get_runtime_state() -> RuntimeState:
    """Get the global RuntimeState singleton."""
    return RuntimeState()


def update_routing_state(
    task_type: str = "n/a",
    selected_model: str = "n/a",
    provider: str = "n/a",
    fallback_used: bool = False,
    fallback_chain: Optional[List[str]] = None,
    routing_rule_source: str = "n/a",
    routing_enabled: bool = False,
    reasoning_model_path_used: bool = False,
) -> None:
    """Convenience: create a LastRoutingDecision and push to state."""
    decision = LastRoutingDecision(
        task_type=task_type,
        selected_model=selected_model,
        provider=provider,
        fallback_used=fallback_used,
        fallback_chain=fallback_chain,
        routing_rule_source=routing_rule_source,
        routing_enabled=routing_enabled,
        reasoning_model_path_used=reasoning_model_path_used,
    )
    get_runtime_state().update_routing(decision)


def update_provider_state(
    model: str = "n/a",
    provider: str = "n/a",
    ttft_ms: Optional[float] = None,
    context_length: int = 0,
    response_length: int = 0,
    success: bool = True,
    error: Optional[str] = None,
) -> None:
    """Convenience: create a LastProviderCall and push to state."""
    call = LastProviderCall(
        model=model,
        provider=provider,
        ttft_ms=ttft_ms,
        context_length=context_length,
        response_length=response_length,
        success=success,
        error=error,
    )
    get_runtime_state().update_provider_call(call)


def update_health_state(
    model: str = "n/a",
    status: str = "unknown",
    latency_ms: Optional[float] = None,
    error: Optional[str] = None,
) -> None:
    """Convenience: create a LastHealthProbe and push to state."""
    probe = LastHealthProbe(
        model=model,
        status=status,
        latency_ms=latency_ms,
        error=error,
    )
    get_runtime_state().update_health_probe(probe)


def format_who_output() -> str:
    """Convenience: format /who output from current runtime state."""
    return get_runtime_state().format_who_output()