import unittest
from unittest.mock import Mock, patch

import httpx
from openai import AuthenticationError, RateLimitError

from backend.chat_models import ChatModel, ChatTurn, ModelsExhausted, list_chat_models
from backend.models import RouterDecision
from backend.models_avalibility import clear_model_cooldown


def api_error(error_type=RateLimitError, status=429):
    response = httpx.Response(
        status,
        headers={"Retry-After": "120"},
        request=httpx.Request("POST", "https://example.test"),
    )
    return error_type("test error", response=response, body=None)


class ChatTurnTests(unittest.TestCase):
    def setUp(self):
        self.primary = ChatModel("google", "test-primary", "Primary")
        self.backup = ChatModel("openrouter", "test-backup:free", "Backup")
        self.models = [self.primary, self.backup]
        for model in self.models:
            self.addCleanup(clear_model_cooldown, model.provider, model.id)
        self.first, self.second = Mock(), Mock()
        clients = {self.primary: self.first, self.backup: self.second}
        self.client = self.enterContext(
            patch("backend.chat_models._client", side_effect=clients.get)
        )

    def test_picker_only_reads_metadata(self):
        names = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
        entries = [
            dict(
                provider="google", id=name, name=name, is_free_tier=True, quota={"remaining": None}
            )
            for name in names
        ]
        free = dict(
            provider="openrouter",
            id="test:free",
            name="Free",
            is_free_tier=True,
            quota={"remaining": 2},
            supported_parameters=["tools", "tool_choice"],
        )
        entries.extend([free, dict(free, id="paid"), dict(free, supported_parameters=[])])
        catalog = {
            "available_models": entries,
            "unavailable_models": [dict(free, quota={"remaining": 0})],
        }
        with patch("backend.chat_models.get_all_models_availability", return_value=catalog):
            self.assertEqual([m.id for m in list_chat_models()], names + ["test:free"])
        self.client.assert_not_called()

    def test_only_failed_step_is_retried_and_cooldown_survives_turn(self):
        self.first.with_structured_output.return_value.invoke.side_effect = api_error()
        decision = RouterDecision(route="direct_answer")
        self.second.with_structured_output.return_value.invoke.return_value = decision
        turn = ChatTurn(self.primary, self.models)
        self.assertEqual(turn.invoke("query", schema=RouterDecision), decision)
        self.assertGreater(self.primary.cooldown["remaining_seconds"], 115)
        turn.invoke("answer")
        ChatTurn(self.primary, self.models).invoke("next question")
        self.first.with_structured_output.return_value.invoke.assert_called_once_with("query")
        self.first.invoke.assert_not_called()
        self.assertEqual(self.second.invoke.call_count, 2)

    def test_stream_falls_back_before_first_token(self):
        self.first.stream.side_effect = api_error()
        self.second.stream.return_value = [Mock(content="reply")]
        turn = ChatTurn(self.primary, self.models)
        self.assertEqual(list(turn.stream("query")), ["reply"])
        self.assertEqual(turn.active, self.backup)

    def test_all_limited_stops_without_repeating_calls(self):
        self.first.invoke.side_effect = self.second.invoke.side_effect = api_error()
        for _ in range(2):
            with self.assertRaises(ModelsExhausted):
                ChatTurn(self.primary, self.models).invoke("query")
        self.assertEqual(self.client.call_count, 2)

    def test_authentication_failure_does_not_switch_providers(self):
        self.first.invoke.side_effect = api_error(AuthenticationError, 401)
        with self.assertRaises(AuthenticationError):
            ChatTurn(self.primary, self.models).invoke("query")
        self.second.invoke.assert_not_called()
        self.assertIsNone(self.primary.cooldown)
