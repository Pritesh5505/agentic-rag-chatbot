import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, islice

from langchain_openai import ChatOpenAI
from openai import APIError

from backend.google_models import parse_retry_after_seconds
from backend.models_avalibility import (
    get_all_models_availability,
    get_model_cooldown,
    mark_model_exhausted,
)

PROVIDERS = {
    "google": ("GOOGLE_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
}
MAX_ATTEMPTS = 4
GOOGLE_FLASH = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
)


@dataclass(frozen=True)
class ChatModel:
    provider: str
    id: str
    name: str

    @property
    def cooldown(self) -> dict | None:
        return get_model_cooldown(self.provider, self.id)


def list_chat_models() -> list[ChatModel]:
    """Cache catalog metadata separately from live, process-local cooldowns."""
    catalog = get_all_models_availability(providers=list(PROVIDERS))
    models = []
    for entry in catalog["available_models"] + catalog["unavailable_models"]:
        provider, model_id = entry["provider"], entry["id"]
        if not entry["is_free_tier"] or entry["quota"]["remaining"] == 0:
            continue
        if provider == "google":
            if model_id not in GOOGLE_FLASH:
                continue
        elif not model_id.endswith(":free") or not {"tools", "tool_choice"}.issubset(
            entry["supported_parameters"] or []
        ):
            continue
        models.append(ChatModel(provider, model_id, entry["name"]))
    return sorted(models, key=lambda m: (m.provider, m.id))


@lru_cache(maxsize=32)
def _client(model: ChatModel) -> ChatOpenAI:
    key, url = PROVIDERS[model.provider]
    return ChatOpenAI(
        model=model.id,
        base_url=url,
        api_key=os.environ[key],
        max_retries=0,
        use_responses_api=False,
        stream_usage=False,
    )


def _quota_delay(exc: APIError) -> int | None:
    body = exc.body if isinstance(exc.body, dict) else {}
    codes = {getattr(exc, "status_code", None), exc.code, body.get("status")}
    quota_codes = {
        429,
        402,
        "429",
        "402",
        "insufficient_quota",
        "rate_limit_exceeded",
        "RESOURCE_EXHAUSTED",
    }
    if codes.isdisjoint(quota_codes):
        return None

    response = getattr(exc, "response", None)
    retry = response.headers.get("retry-after", "") if response is not None else ""
    return parse_retry_after_seconds(body, str(exc), retry)


class ModelsExhausted(Exception):
    """No eligible model remains for this turn."""


class ChatTurn:
    """Keep the active model local to one request, including all graph nodes."""

    def __init__(self, selected: ChatModel, models: list[ChatModel]):
        self.selected = self.active = selected
        # Prefer another provider when a limit may apply to the whole account.
        others = sorted(models, key=lambda m: m.provider == selected.provider)
        self._remaining = iter(m for m in others if m != selected)

    @property
    def caption(self) -> str:
        if self.active != self.selected:
            return f"{self.selected.name} reached its limit. Switched to {self.active.name}."
        return self.active.name

    def invoke(self, messages, *, schema=None, tools=None):
        return next(self._run(messages, schema=schema, tools=tools))

    def stream(self, messages):
        yield from self._run(messages, stream=True)

    def _run(self, messages, *, schema=None, tools=None, stream=False):
        candidates = chain([self.active], self._remaining)
        available = (model for model in candidates if not model.cooldown)
        for model in islice(available, MAX_ATTEMPTS):
            self.active = model
            client = _client(model)
            if schema:
                client = client.with_structured_output(schema, method="function_calling")
            elif tools:
                client = client.bind_tools(tools, parallel_tool_calls=False)

            try:
                if not stream:
                    yield client.invoke(messages)
                    return
                for chunk in client.stream(messages):
                    if chunk.content:
                        yield chunk.content
                return
            except APIError as exc:
                delay = _quota_delay(exc)
                if delay is None:
                    raise
                mark_model_exhausted(model.provider, model.id, delay)
        raise ModelsExhausted("Chat limits reached. Choose another model or try again later.")
