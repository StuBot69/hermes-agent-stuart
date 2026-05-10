"""Tests for hermes_cli/route_command.py — /route command handler."""

from __future__ import annotations

import pytest
from hermes_cli.route_command import handle_route_command
from agent.task_router import TaskRouter
from agent.model_health import ModelHealthChecker


@pytest.fixture
def config():
    return {
        "routing": {
            "coding": "qwen/qwen3-coder:free",
            "planning": "openrouter/owl-alpha",
            "reasoning": "openrouter/owl-alpha",
            "validation": "qwen2.5-7b-instruct",
            "execution": "openrouter/owl-alpha",
            "other": "openrouter/owl-alpha",
        },
        "fallbacks": {
            "coding": ["qwen/qwen3-next-80b-a3b-instruct:free"],
        },
        "local_models": {
            "qwen2.5-7b-instruct": {
                "provider": "llamacpp",
                "base_url": "http://localhost:11434/v1",
                "model": "qwen2.5-7b-instruct",
            }
        },
        "providers": {
            "openrouter": {
                "models": [
                    "openrouter/owl-alpha",
                    "qwen/qwen3-coder:free",
                ]
            }
        },
    }


@pytest.fixture
def router(config):
    return TaskRouter(config=config)


@pytest.fixture
def health():
    return ModelHealthChecker()


class TestHandleRouteCommand:
    """Test the handle_route_command function."""

    def test_show(self, config, router, health):
        result = handle_route_command("show", config, router, health)
        assert "MODEL ROUTING TABLE" in result
        assert "coding" in result
        assert "qwen/qwen3-coder:free" in result

    def test_empty_args_shows(self, config, router, health):
        result = handle_route_command("", config, router, health)
        assert "MODEL ROUTING TABLE" in result

    def test_set_routing(self, config, router, health):
        result = handle_route_command("set coding custom/model", config, router, health)
        assert "✓" in result
        assert "custom/model" in result
        assert router._routing["coding"] == "custom/model"

    def test_set_invalid_task(self, config, router, health):
        result = handle_route_command("set invalid_task model", config, router, health)
        assert "Unknown task type" in result

    def test_set_missing_args(self, config, router, health):
        result = handle_route_command("set coding", config, router, health)
        assert "Usage:" in result

    def test_reset(self, config, router, health):
        router.set_routing("coding", "custom/model")
        result = handle_route_command("reset", config, router, health)
        assert "✓" in result
        assert router._routing["coding"] == "qwen/qwen3-coder:free"

    def test_health(self, config, router, health):
        result = handle_route_command("health", config, router, health)
        assert "HEALTH" in result.upper()

    def test_models(self, config, router, health):
        result = handle_route_command("models", config, router, health)
        assert "AVAILABLE MODELS" in result
        assert "qwen/qwen3-coder:free" in result
        assert "[FREE]" in result

    def test_unknown_subcommand(self, config, router, health):
        result = handle_route_command("foobar", config, router, health)
        assert "Unknown subcommand" in result

    def test_no_router_created(self, config):
        """Should work without pre-created router (lazy creation)."""
        result = handle_route_command("show", config)
        assert "MODEL ROUTING TABLE" in result

    def test_no_config(self):
        """Should work with empty config."""
        result = handle_route_command("show", {})
        assert "MODEL ROUTING TABLE" in result
