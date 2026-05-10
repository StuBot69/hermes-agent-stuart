"""Tests for agent/model_health.py — health checking and probing."""

from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock
from agent.model_health import ModelHealthChecker


class TestModelHealthChecker:
    """Test the ModelHealthChecker class."""

    def test_create(self):
        hc = ModelHealthChecker()
        assert hc._probe_interval_s == 60
        assert hc._probe_timeout_s == 10

    def test_custom_interval(self):
        hc = ModelHealthChecker(probe_interval_s=30, probe_timeout_s=5)
        assert hc._probe_interval_s == 30
        assert hc._probe_timeout_s == 5

    def test_register_models(self):
        hc = ModelHealthChecker()
        hc.register_models(["model-a", "model-b"])
        health = hc.get_all_health()
        assert "model-a" in health
        assert "model-b" in health
        # New models assumed healthy
        assert health["model-a"]["healthy"] is True

    def test_is_healthy_unknown(self):
        """Unknown models should be assumed healthy."""
        hc = ModelHealthChecker()
        assert hc.is_healthy("unknown-model") is True

    def test_is_healthy_cached(self):
        hc = ModelHealthChecker()
        hc.register_models(["model-a"])
        hc.update_external("model-a", healthy=False)
        assert hc.is_healthy("model-a") is False

    def test_get_latency_ms(self):
        hc = ModelHealthChecker()
        hc.register_models(["model-a"])
        hc.update_external("model-a", healthy=True, latency_ms=42.5)
        assert hc.get_latency_ms("model-a") == 42.5

    def test_get_latency_ms_unknown(self):
        hc = ModelHealthChecker()
        assert hc.get_latency_ms("unknown") == 0.0

    def test_get_health(self):
        hc = ModelHealthChecker()
        hc.register_models(["model-a"])
        hc.update_external("model-a", healthy=True, latency_ms=10.0)
        info = hc.get_health("model-a")
        assert info is not None
        assert info["healthy"] is True
        assert info["latency_ms"] == 10.0

    def test_get_health_unknown(self):
        hc = ModelHealthChecker()
        assert hc.get_health("unknown") is None

    def test_get_all_health(self):
        hc = ModelHealthChecker()
        hc.register_models(["a", "b"])
        all_h = hc.get_all_health()
        assert len(all_h) == 2

    def test_update_external(self):
        hc = ModelHealthChecker()
        hc.update_external("model-x", healthy=False, latency_ms=0.0, error="timeout")
        assert hc.is_healthy("model-x") is False
        info = hc.get_health("model-x")
        assert info["error"] == "timeout"

    def test_is_openrouter_model(self):
        hc = ModelHealthChecker()
        assert hc._is_openrouter_model("openrouter/owl-alpha") is True
        assert hc._is_openrouter_model("qwen/qwen3-coder:free") is True
        assert hc._is_openrouter_model("anthropic/claude-sonnet-4-6") is True
        assert hc._is_openrouter_model("deepseek/deepseek-v4-flash") is True

    def test_is_not_openrouter_model(self):
        hc = ModelHealthChecker()
        assert hc._is_openrouter_model("qwen2.5-7b-instruct") is False
        assert hc._is_openrouter_model("llama-3.1-70b-instruct") is False

    def test_is_local_model(self):
        hc = ModelHealthChecker()
        assert hc._is_local_model("qwen2.5-7b-instruct") is True
        assert hc._is_local_model("llama-3.1-70b-instruct.gguf") is True

    def test_is_not_local_model(self):
        hc = ModelHealthChecker()
        assert hc._is_local_model("openrouter/owl-alpha") is False
        assert hc._is_local_model("qwen/qwen3-coder:free") is False

    @patch("agent.model_health.requests.get")
    def test_probe_local_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        hc = ModelHealthChecker()
        result = hc._probe_local()
        assert result[0] is True  # healthy
        assert result[1] == ""  # no error

    @patch("agent.model_health.requests.get")
    def test_probe_local_failure(self, mock_get):
        mock_get.side_effect = Exception("Connection refused")

        hc = ModelHealthChecker()
        result = hc._probe_local()
        assert result[0] is False
        assert "No local LLM server reachable" in result[1]

    @patch("agent.model_health.requests.post")
    @patch("agent.model_health.os.environ.get")
    def test_probe_openrouter_success(self, mock_env, mock_post):
        mock_env.return_value = "test-key"
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_post.return_value = mock_resp

        hc = ModelHealthChecker()
        healthy, error = hc._probe_openrouter("qwen/qwen3-coder:free")
        assert healthy is True
        assert error == ""

    @patch("agent.model_health.os.environ.get")
    def test_probe_openrouter_no_key(self, mock_env):
        mock_env.return_value = ""
        hc = ModelHealthChecker()
        healthy, error = hc._probe_openrouter("qwen/qwen3-coder:free")
        assert healthy is False
        assert "OPENROUTER_API_KEY not set" in error

    @patch("agent.model_health.requests.post")
    @patch("agent.model_health.os.environ.get")
    def test_probe_openrouter_404(self, mock_env, mock_post):
        mock_env.return_value = "test-key"
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_post.return_value = mock_resp

        hc = ModelHealthChecker()
        healthy, error = hc._probe_openrouter("unknown/model")
        assert healthy is False
        assert "404" in error

    @patch("agent.model_health.requests.post")
    @patch("agent.model_health.os.environ.get")
    def test_probe_openrouter_429_is_healthy(self, mock_env, mock_post):
        """429 rate limit means the model is reachable, just throttled."""
        mock_env.return_value = "test-key"
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_post.return_value = mock_resp

        hc = ModelHealthChecker()
        healthy, error = hc._probe_openrouter("qwen/qwen3-coder:free")
        assert healthy is True
        assert "429" in error

    @patch("agent.model_health.requests.post")
    @patch("agent.model_health.os.environ.get")
    def test_probe_openrouter_timeout(self, mock_env, mock_post):
        mock_env.return_value = "test-key"
        import requests as req
        mock_post.side_effect = req.exceptions.Timeout()

        hc = ModelHealthChecker()
        healthy, error = hc._probe_openrouter("qwen/qwen3-coder:free")
        assert healthy is False
        assert "Timeout" in error

    def test_probe_now(self):
        hc = ModelHealthChecker()
        hc.register_models(["qwen2.5-7b-instruct"])
        # This will actually probe localhost:11434
        # We just verify it doesn't crash
        result = hc.probe_now("qwen2.5-7b-instruct")
        assert isinstance(result, bool)

    def test_start_stop(self):
        hc = ModelHealthChecker(probe_interval_s=1)
        hc.register_models(["qwen2.5-7b-instruct"])
        hc.start()
        assert hc._thread is not None
        assert hc._thread.is_alive()
        hc.stop()
        # After stop(), thread is set to None
        assert hc._thread is None

    def test_double_start(self):
        hc = ModelHealthChecker(probe_interval_s=1)
        hc.start()
        hc.start()  # Should not crash
        hc.stop()
