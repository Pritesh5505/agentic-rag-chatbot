from unittest.mock import MagicMock

import pytest

from backend import google_models, models_avalibility


def _mock_response(payload):
    response = MagicMock()
    response.json.return_value = payload
    return response


def test_google_filters_non_chat_models(monkeypatch):
    payload = {
        "models": [
            {
                "name": "models/gemini-2.5-flash",
                "displayName": "Gemini 2.5 Flash",
                "supportedGenerationMethods": ["generateContent", "countTokens"],
                "inputTokenLimit": 1048576,
                "outputTokenLimit": 65536,
            },
            {
                "name": "models/gemini-2.5-flash-preview-tts",
                "displayName": "TTS",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/lyria-4",
                "displayName": "Lyria 4",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/text-embedding-004",
                "displayName": "Embedding",
                "supportedGenerationMethods": ["embedContent"],
            },
        ]
    }
    monkeypatch.setattr(google_models.requests, "get", lambda *a, **kw: _mock_response(payload))

    models = google_models.get_google_models(api_key="test-key")
    assert [m["id"] for m in models] == ["gemini-2.5-flash"]


def test_openrouter_marks_free_models_unavailable_when_daily_quota_exhausted(monkeypatch):
    key_payload = {
        "data": {
            "label": "sk-or-test",
            "is_free_tier": True,
            "free_model_daily_requests": {"used": 50, "limit": 50, "remaining": 0},
            "usage_daily": 0,
            "usage_weekly": 0,
            "usage_monthly": 0,
            "usage": 0,
            "limit": None,
            "limit_remaining": None,
            "limit_reset": None,
        }
    }
    models_payload = {
        "data": [
            {
                "id": "google/gemma-4-31b-it:free",
                "name": "Gemma 4 31B (free)",
                "context_length": 262144,
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            },
            {
                "id": "google/lyria-4",
                "name": "Lyria 4",
                "context_length": 1000,
                "pricing": {"prompt": "0", "completion": "0", "request": "0.1"},
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["text", "audio"],
                },
            },
        ]
    }

    def fake_get(url, **kwargs):
        if url == models_avalibility.OPENROUTER_KEY_URL:
            return _mock_response(key_payload)
        return _mock_response(models_payload)

    monkeypatch.setattr(models_avalibility.requests, "get", fake_get)

    models, status = models_avalibility.get_openrouter_models(free_only=True, api_key="or-key")
    assert len(models) == 1
    assert models[0]["id"] == "google/gemma-4-31b-it:free"
    assert models[0]["available"] is False
    assert "exhausted" in models[0]["availability_reason"].lower()
    assert models[0]["quota"]["remaining"] == 0
    assert status["quota_supported"] is True


def test_huggingface_zero_credits_marks_models_unavailable(monkeypatch):
    def fake_get(url, **kwargs):
        if url == models_avalibility.HF_WHOAMI_URL:
            return _mock_response({"name": "tester", "isPro": False, "billingMode": "prepaid"})
        if url == models_avalibility.HF_CREDITS_URL:
            return _mock_response({"balanceUsd": 0, "billingMode": "prepaid"})
        if url == models_avalibility.HF_USAGE_URL:
            return _mock_response(
                {
                    "usage": {
                        "inferenceProviders": {
                            "usedNanoUsd": 0,
                            "includedNanoUsd": 0,
                            "numRequests": 0,
                        }
                    }
                }
            )
        return _mock_response(
            {
                "data": [
                    {
                        "id": "meta-llama/Llama-3.3-70B-Instruct",
                        "architecture": {
                            "input_modalities": ["text"],
                            "output_modalities": ["text"],
                        },
                        "providers": [
                            {"status": "live", "is_free": False, "context_length": 131072}
                        ],
                    }
                ]
            },
        )

    monkeypatch.setattr(models_avalibility.requests, "get", fake_get)

    models, status = models_avalibility.get_huggingface_models(free_only=True, api_key="hf-key")
    assert len(models) == 1
    assert models[0]["available"] is False
    assert "credits" in models[0]["availability_reason"].lower()
    assert status["quota"]["has_credits"] is False


def test_removed_provider_is_never_contacted(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("Removed provider must not receive requests")

    monkeypatch.setattr(models_avalibility.requests, "get", unexpected_request)
    monkeypatch.setattr(models_avalibility.requests, "post", unexpected_request)
    summary = models_avalibility.get_all_models_availability(providers=["openai"])
    assert summary["providers"] == {}


def test_google_retry_delay_from_quota_error():
    error = {"details": [{"retryDelay": "45s"}]}
    assert google_models.parse_retry_after_seconds(error, "") == 45
    assert google_models.parse_retry_after_seconds({}, "Retry in 30s") == 30
