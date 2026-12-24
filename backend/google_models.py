import math
import os
import re
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

GOOGLE_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"

_NON_CHAT_PATTERNS = (
    "-tts",
    "-image",
    "nano-banana",
    "lyria-",
    "-transcribe",
    "-robotics",
    "-computer-use",
    "deep-research",
    "antigravity-preview",
)


def _is_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(pattern in lowered for pattern in _NON_CHAT_PATTERNS)


def get_google_models(
    include_non_chat: bool = False,
    api_key: str | None = None,
    timeout: int = 30,
) -> list[dict[str, Any]]:
    """Fetch Google Gemini/Gemma models supporting generateContent."""
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        return []

    headers = {"x-goog-api-key": key}
    models: list[dict[str, Any]] = []
    page_token: str | None = None

    try:
        while True:
            params = {"pageToken": page_token} if page_token else {}
            response = requests.get(
                GOOGLE_MODELS_URL,
                headers=headers,
                params=params,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()

            for model in data.get("models", []):
                methods = model.get("supportedGenerationMethods", [])
                if "generateContent" not in methods:
                    continue

                model_id = model["name"].replace("models/", "")
                if not include_non_chat and not _is_chat_model(model_id):
                    continue

                models.append(
                    {
                        "provider": "google",
                        "id": model_id,
                        "name": model.get("displayName") or model_id,
                        "description": model.get("description"),
                        "input_token_limit": model.get("inputTokenLimit"),
                        "output_token_limit": model.get("outputTokenLimit"),
                        "supported_methods": methods,
                        "is_free_tier": True,
                        "quota_supported": False,
                    }
                )

            page_token = data.get("nextPageToken")
            if not page_token:
                break

        return models
    except requests.exceptions.RequestException:
        return []


def parse_retry_after_seconds(payload: dict[str, Any], text: str, header: str = "") -> int:
    if header.isdigit():
        return max(1, int(header))

    error = payload.get("error", payload)
    if isinstance(error, dict):
        for detail in error.get("details") or []:
            delay = detail.get("retryDelay") if isinstance(detail, dict) else None
            if isinstance(delay, str) and (match := re.fullmatch(r"(\d+(?:\.\d+)?)s", delay)):
                return max(1, math.ceil(float(match.group(1))))
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    return max(1, math.ceil(float(match.group(1)))) if match else 60


if __name__ == "__main__":
    from pprint import pprint

    models = get_google_models()
    print(f"Google chat models count: {len(models)}")
    pprint(models)
