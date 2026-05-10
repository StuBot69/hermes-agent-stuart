"""Tests for agent/task_router.py — task classification and model resolution."""

from __future__ import annotations

import pytest
from agent.task_router import TaskRouter, classify_task, TASK_TYPES, DEFAULT_ROUTING, DEFAULT_FALLBACKS


# ── Task classification tests ────────────────────────────────────────────────

class TestClassifyTask:
    """Test the classify_task() function."""

    def test_coding_typescript(self):
        assert classify_task("Fix the TypeScript bug in the component") == "coding"

    def test_coding_python(self):
        assert classify_task("Write a Python script to parse JSON") == "coding"

    def test_coding_refactor(self):
        assert classify_task("Refactor the auth module to use async") == "coding"

    def test_coding_function(self):
        assert classify_task("Add a new function to handle validation") == "coding"

    def test_coding_git(self):
        assert classify_task("Commit the changes and open a PR") == "coding"

    def test_planning_architecture(self):
        assert classify_task("Plan the microservice architecture") == "planning"

    def test_planning_design(self):
        assert classify_task("Design the database schema") == "planning"

    def test_planning_roadmap(self):
        assert classify_task("Create a roadmap for Q3") == "planning"

    def test_reasoning_explain(self):
        assert classify_task("Explain why this algorithm is O(n log n)") == "reasoning"

    def test_reasoning_compare(self):
        assert classify_task("Compare React vs Vue for this use case") == "reasoning"

    def test_reasoning_tradeoffs(self):
        assert classify_task("What are the trade-offs of using microservices?") == "reasoning"

    def test_validation_review(self):
        assert classify_task("Review the code for security issues") == "validation"

    def test_validation_audit(self):
        assert classify_task("Audit the security configuration") == "validation"

    def test_validation_verify(self):
        assert classify_task("Verify the API responses match the schema") == "validation"

    def test_validation_check_logs(self):
        assert classify_task("Check the logs for errors") == "validation"

    def test_execution_run(self):
        assert classify_task("Run the test suite") == "execution"

    def test_execution_deploy(self):
        assert classify_task("Deploy to production") == "execution"

    def test_execution_build(self):
        assert classify_task("Build the Docker image") == "execution"

    def test_other_greeting(self):
        assert classify_task("Hello, how are you?") == "other"

    def test_other_simple(self):
        assert classify_task("What's the weather like?") == "other"

    def test_empty_string(self):
        assert classify_task("") == "other"

    def test_none_input(self):
        assert classify_task(None) == "other"

    def test_review_code_is_validation_not_coding(self):
        """'Review the code' should be validation, not coding."""
        assert classify_task("Review the code for issues") == "validation"

    def test_run_tests_is_execution_not_coding(self):
        """'Run the tests' should be execution, not coding."""
        assert classify_task("Run the tests") == "execution"


# ── TaskRouter tests ─────────────────────────────────────────────────────────

class TestTaskRouter:
    """Test the TaskRouter class."""

    def test_default_routing(self):
        router = TaskRouter()
        for task_type in TASK_TYPES:
            assert task_type in router._routing
            assert task_type in router._fallbacks

    def test_config_override(self):
        config = {"routing": {"coding": "custom/model"}}
        router = TaskRouter(config=config)
        assert router._routing["coding"] == "custom/model"
        # Other types should still be defaults
        assert router._routing["planning"] == DEFAULT_ROUTING["planning"]

    def test_resolve_returns_required_keys(self):
        router = TaskRouter()
        result = router.resolve("test-session", "Fix the bug")
        assert "provider" in result
        assert "model" in result
        assert "task_type" in result
        assert "base_url" in result
        assert "api_key" in result
        assert "source" in result

    def test_resolve_coding_task(self):
        router = TaskRouter()
        result = router.resolve("test-session", "Fix the TypeScript bug")
        assert result["task_type"] == "coding"
        assert result["model"] == "qwen/qwen3-coder:free"
        assert result["provider"] == "openrouter"

    def test_resolve_planning_task(self):
        router = TaskRouter()
        result = router.resolve("test-session", "Plan the architecture")
        assert result["task_type"] == "planning"

    def test_resolve_reasoning_task(self):
        router = TaskRouter()
        result = router.resolve("test-session", "Explain the trade-offs")
        assert result["task_type"] == "reasoning"

    def test_resolve_validation_task(self):
        router = TaskRouter()
        result = router.resolve("test-session", "Review the code")
        assert result["task_type"] == "validation"

    def test_resolve_execution_task(self):
        router = TaskRouter()
        result = router.resolve("test-session", "Run the tests")
        assert result["task_type"] == "execution"

    def test_resolve_other_task(self):
        router = TaskRouter()
        result = router.resolve("test-session", "Hello there")
        assert result["task_type"] == "other"

    def test_session_sticky_model(self):
        """Once a model is used for a task type in a session, it should stick."""
        router = TaskRouter()
        # First call sets the sticky model
        r1 = router.resolve("s1", "Fix the bug")
        assert r1["source"] == "routing_table"
        # Second call with same task type should return sticky
        r2 = router.resolve("s1", "Refactor the module")
        assert r2["source"] == "session_sticky"
        assert r2["model"] == r1["model"]

    def test_different_sessions_independent(self):
        """Different sessions should have independent sticky models."""
        router = TaskRouter()
        r1 = router.resolve("s1", "Fix the bug")
        r2 = router.resolve("s2", "Fix the bug")
        # Both should be from routing_table (first call for each session)
        assert r1["source"] == "routing_table"
        assert r2["source"] == "routing_table"

    def test_set_routing(self):
        router = TaskRouter()
        router.set_routing("coding", "custom/coder-model")
        assert router._routing["coding"] == "custom/coder-model"

    def test_set_routing_invalid_task(self):
        router = TaskRouter()
        with pytest.raises(ValueError, match="Unknown task type"):
            router.set_routing("invalid_task", "some/model")

    def test_set_fallbacks(self):
        router = TaskRouter()
        router.set_fallbacks("coding", ["fb1", "fb2"])
        assert router._fallbacks["coding"] == ["fb1", "fb2"]

    def test_set_fallbacks_invalid_task(self):
        router = TaskRouter()
        with pytest.raises(ValueError, match="Unknown task type"):
            router.set_fallbacks("invalid", ["fb1"])

    def test_reset_to_defaults(self):
        router = TaskRouter()
        router.set_routing("coding", "custom/model")
        router.reset_to_defaults()
        assert router._routing["coding"] == DEFAULT_ROUTING["coding"]

    def test_clear_session(self):
        router = TaskRouter()
        router.resolve("s1", "Fix the bug")
        assert "s1" in router._session_state
        router.clear_session("s1")
        assert "s1" not in router._session_state

    def test_health_aware_routing(self):
        """Router should skip unhealthy models and use fallbacks."""
        router = TaskRouter()
        # Mark primary coding model as unhealthy
        router.update_health("qwen/qwen3-coder:free", healthy=False)
        result = router.resolve("s1", "Fix the bug")
        # Should use first healthy fallback
        assert result["source"] == "fallback"
        assert result["model"] in DEFAULT_FALLBACKS["coding"]

    def test_all_unhealthy_uses_primary(self):
        """When all models are unhealthy, should still return primary."""
        router = TaskRouter()
        router.update_health("qwen/qwen3-coder:free", healthy=False)
        for fb in DEFAULT_FALLBACKS["coding"]:
            router.update_health(fb, healthy=False)
        result = router.resolve("s1", "Fix the bug")
        assert result["source"] == "unhealthy_primary"
        assert result["model"] == "qwen/qwen3-coder:free"

    def test_get_routing_table(self):
        router = TaskRouter()
        table = router.get_routing_table()
        assert "routing" in table
        assert "fallbacks" in table
        assert "health" in table
        assert "sessions" in table

    def test_get_task_type(self):
        router = TaskRouter()
        assert router.get_task_type("Fix the bug") == "coding"
        assert router.get_task_type("Hello") == "other"

    def test_resolve_model_to_provider_openrouter(self):
        router = TaskRouter()
        provider, model, base_url, api_key = router._resolve_model_to_provider("qwen/qwen3-coder:free")
        assert provider == "openrouter"
        assert model == "qwen/qwen3-coder:free"
        assert "openrouter.ai" in base_url

    def test_resolve_model_to_provider_openrouter_prefixed(self):
        router = TaskRouter()
        provider, model, base_url, api_key = router._resolve_model_to_provider("openrouter/owl-alpha")
        assert provider == "openrouter"
        assert model == "owl-alpha"

    def test_resolve_model_to_provider_local(self):
        config = {
            "local_models": {
                "qwen2.5-7b-instruct": {
                    "provider": "llamacpp",
                    "base_url": "http://localhost:11434/v1",
                    "model": "qwen2.5-7b-instruct",
                }
            }
        }
        router = TaskRouter(config=config)
        provider, model, base_url, api_key = router._resolve_model_to_provider("qwen2.5-7b-instruct")
        assert provider == "llamacpp"
        assert base_url == "http://localhost:11434/v1"

    def test_prefer_free_from_config(self):
        """When config has prefer_free=true, router should be created with it."""
        config = {"routing": {"prefer_free": True}}
        router = TaskRouter(config=config)
        assert router._prefer_free is True

    def test_thread_safety(self):
        """Router should be thread-safe (basic smoke test)."""
        import threading
        router = TaskRouter()
        results = []

        def resolve_task(msg):
            result = router.resolve("shared-session", msg)
            results.append(result["task_type"])

        threads = [
            threading.Thread(target=resolve_task, args=("Fix the bug",)),
            threading.Thread(target=resolve_task, args=("Plan the arch",)),
            threading.Thread(target=resolve_task, args=("Explain why",)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 3
        assert "coding" in results
        assert "planning" in results
        assert "reasoning" in results
