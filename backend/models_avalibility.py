import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import requests
from dotenv import load_dotenv

from backend.google_models import get_google_models, probe_google_model

load_dotenv()

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
HF_WHOAMI_URL = "https://huggingface.co/api/whoami-v2"
HF_CREDITS_URL = "https://huggingface.co/api/settings/billing/credits"
HF_USAGE_URL = "https://huggingface.co/api/settings/billing/usage-v2"
HF_ROUTER_MODELS_URL = "https://router.huggingface.co/v1/models"
OPENAI_MODELS_URL = "https://api.openai.com/v1/models"

_OPENAI_NON_CHAT_PATTERNS = (
    "embedding",
    "whisper",
    "tts",
    "dall-e",
    "gpt-image",
    "sora",
    "moderation",
    "transcribe",
    "realtime",
    "audio",
    "search-api",
)

# In-memory cooldown tracker keyed by (provider, model_id) -> {"expires_at": float, "reason": str}
_MODEL_COOLDOWNS: dict[tuple[str, str], dict[str, Any]] = {}


def mark_model_exhausted(
    provider: str,
    model_id: str,
    cooldown_seconds: int = 60,
    reason: str = "Rate limit / quota exceeded (429)",
) -> None:
    """Temporarily mark a model unavailable after a 429 or quota error."""
    _MODEL_COOLDOWNS[(provider, model_id)] = {
        "expires_at": time.time() + max(1, cooldown_seconds),
        "reason": reason,
    }


def clear_model_cooldown(provider: str, model_id: str) -> None:
    _MODEL_COOLDOWNS.pop((provider, model_id), None)


def get_model_cooldown(provider: str, model_id: str) -> dict[str, Any] | None:
    entry = _MODEL_COOLDOWNS.get((provider, model_id))
    if not entry:
        return None
    remaining = entry["expires_at"] - time.time()
    if remaining <= 0:
        _MODEL_COOLDOWNS.pop((provider, model_id), None)
        return None
    return {
        "remaining_seconds": int(remaining),
        "reason": entry["reason"],
    }


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _build_quota_info(
    used: float | int | None,
    limit: float | int | None,
    remaining: float | int | None,
    unit: str,
    resets: str | None = None,
    label: str | None = None,
    supported: bool = True,
) -> dict[str, Any]:
    remaining_pct = None
    if limit is not None and limit > 0 and remaining is not None:
        remaining_pct = round(max(0.0, min(100.0, (remaining / limit) * 100.0)), 1)

    return {
        "supported": supported,
        "used": used,
        "limit": limit,
        "remaining": remaining,
        "remaining_pct": remaining_pct,
        "unit": unit,
        "resets": resets,
        "label": label,
    }


def _build_model_entry(
    *,
    provider: str,
    model_id: str,
    name: str,
    context_length: int | None,
    input_modalities: list[str],
    is_free_tier: bool,
    available: bool,
    availability_reason: str | None,
    quota: dict[str, Any],
) -> dict[str, Any]:
    cooldown = get_model_cooldown(provider, model_id)
    if cooldown:
        available = False
        availability_reason = f"{cooldown['reason']} ({cooldown['remaining_seconds']}s left)"

    return {
        "provider": provider,
        "id": model_id,
        "name": name,
        "context_length": context_length,
        "input_modalities": input_modalities,
        "is_free_tier": is_free_tier,
        "available": available,
        "availability_reason": availability_reason,
        "quota": quota,
    }


# ── OpenRouter ────────────────────────────────────────────────────────────────


def get_openrouter_quota(
    api_key: str | None = None,
    timeout: int = 20,
) -> dict[str, Any] | None:
    """Fetch OpenRouter API key quota, daily free-model requests, and credit limits."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        response = requests.get(OPENROUTER_KEY_URL, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()["data"]
        free_reqs = data.get("free_model_daily_requests") or {}
        used = free_reqs.get("used")
        limit = free_reqs.get("limit")
        remaining = free_reqs.get("remaining")
        remaining_pct = (
            round((remaining / limit) * 100.0, 1)
            if limit and remaining is not None
            else None
        )

        return {
            "key_label": data.get("label"),
            "is_free_tier": data.get("is_free_tier"),
            "free_requests": {
                "used": used,
                "limit": limit,
                "remaining": remaining,
                "remaining_pct": remaining_pct,
                "resets": "daily_utc",
            },
            "usage": {
                "daily": data.get("usage_daily"),
                "weekly": data.get("usage_weekly"),
                "monthly": data.get("usage_monthly"),
                "total": data.get("usage"),
            },
            "credit_limit": {
                "limit": data.get("limit"),
                "remaining": data.get("limit_remaining"),
                "reset": data.get("limit_reset"),
            },
        }
    except (requests.exceptions.RequestException, KeyError, ValueError):
        return None


def _is_openrouter_free_chat_model(model: dict[str, Any]) -> bool:
    model_id = model.get("id", "")
    pricing = model.get("pricing") or {}
    out_mods = (model.get("architecture") or {}).get("output_modalities") or []
    if "text" not in out_mods or "audio" in out_mods:
        return False

    prompt_cost = _to_float(pricing.get("prompt"), 1.0)
    completion_cost = _to_float(pricing.get("completion"), 1.0)
    request_cost = _to_float(pricing.get("request"), 0.0)
    zero_cost = prompt_cost == 0.0 and completion_cost == 0.0 and request_cost == 0.0
    return model_id.endswith(":free") or model_id == "openrouter/free" or zero_cost


def get_openrouter_models(
    free_only: bool = True,
    api_key: str | None = None,
    quota: dict[str, Any] | None = None,
    timeout: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch OpenRouter chat models annotated with current key quota."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        return [], {"configured": False, "error": "OPENROUTER_API_KEY not set"}

    if quota is None:
        quota = get_openrouter_quota(api_key=key, timeout=timeout)

    headers = {"Authorization": f"Bearer {key}"}
    try:
        response = requests.get(OPENROUTER_MODELS_URL, headers=headers, timeout=timeout)
        response.raise_for_status()
        raw_models = response.json().get("data", [])
    except (requests.exceptions.RequestException, ValueError) as exc:
        return [], {"configured": True, "error": str(exc), "quota": quota}

    free_reqs = (quota or {}).get("free_requests") or {}
    free_remaining = free_reqs.get("remaining")
    free_limit = free_reqs.get("limit")
    free_used = free_reqs.get("used")
    credit_remaining = ((quota or {}).get("credit_limit") or {}).get("remaining")
    has_paid_credit = credit_remaining is not None and credit_remaining > 0

    models: list[dict[str, Any]] = []
    for raw in raw_models:
        arch = raw.get("architecture") or {}
        out_mods = arch.get("output_modalities") or []
        if "text" not in out_mods or "audio" in out_mods:
            continue

        is_free = _is_openrouter_free_chat_model(raw)
        if free_only and not is_free:
            continue

        if is_free:
            exhausted = free_remaining is not None and free_remaining <= 0 and not has_paid_credit
            available = not exhausted
            reason = (
                f"Daily free quota exhausted ({free_used}/{free_limit})"
                if exhausted
                else None
            )
            label = (
                f"{free_remaining}/{free_limit} free reqs left today"
                if free_remaining is not None and free_limit is not None
                else "Free tier (quota unknown)"
            )
            model_quota = _build_quota_info(
                used=free_used,
                limit=free_limit,
                remaining=free_remaining,
                unit="requests",
                resets="daily_utc",
                label=label,
                supported=quota is not None,
            )
        else:
            available = has_paid_credit or (quota is not None and not quota.get("is_free_tier"))
            reason = None if available else "Paid model (no credit balance)"
            model_quota = _build_quota_info(
                used=(quota or {}).get("usage", {}).get("daily"),
                limit=((quota or {}).get("credit_limit") or {}).get("limit"),
                remaining=credit_remaining,
                unit="usd",
                resets=((quota or {}).get("credit_limit") or {}).get("reset"),
                label="Paid credit balance" if available else "Paid plan",
                supported=quota is not None,
            )

        models.append(
            _build_model_entry(
                provider="openrouter",
                model_id=raw["id"],
                name=raw.get("name") or raw["id"],
                context_length=raw.get("context_length"),
                input_modalities=arch.get("input_modalities") or ["text"],
                is_free_tier=is_free,
                available=available,
                availability_reason=reason,
                quota=model_quota,
            )
        )

    provider_status = {
        "configured": True,
        "error": None,
        "quota_supported": quota is not None,
        "quota": quota,
        "models_count": len(models),
    }
    return models, provider_status


# ── Google Gemini ─────────────────────────────────────────────────────────────


def get_google_availability(
    api_key: str | None = None,
    timeout: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch Google Gemini/Gemma chat models.

    Note: Google's generativelanguage API does not expose remaining RPM/RPD/TPM
    quota via an endpoint; availability reflects local 429 cooldown tracking.
    """
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        return [], {"configured": False, "error": "GOOGLE_API_KEY not set"}

    raw_models = get_google_models(include_non_chat=False, api_key=key, timeout=timeout)
    if not raw_models:
        return [], {
            "configured": True,
            "quota_supported": False,
            "error": "No Google chat models returned (check API key or network)",
            "models_count": 0,
        }

    quota_template = _build_quota_info(
        used=None,
        limit=None,
        remaining=None,
        unit="rpm_rpd",
        resets="midnight_pt",
        label="Not exposed by Google API (429-tracked)",
        supported=False,
    )

    models = [
        _build_model_entry(
            provider="google",
            model_id=m["id"],
            name=m["name"],
            context_length=m.get("input_token_limit"),
            input_modalities=["text"],
            is_free_tier=True,
            available=True,
            availability_reason=None,
            quota=dict(quota_template),
        )
        for m in raw_models
    ]

    provider_status = {
        "configured": True,
        "error": None,
        "quota_supported": False,
        "quota_note": "Google Gemini Developer API does not expose remaining quota; tracked locally on 429.",
        "models_count": len(models),
    }
    return models, provider_status


# ── Hugging Face Inference Providers ──────────────────────────────────────────


def get_huggingface_quota(
    api_key: str | None = None,
    timeout: int = 20,
) -> dict[str, Any] | None:
    """Fetch Hugging Face account tier, prepaid balance, and inference usage."""
    token = api_key or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        return None

    headers = {"Authorization": f"Bearer {token}"}
    now_s = int(time.time())
    start_s = now_s - 30 * 86400

    try:
        who_resp = requests.get(HF_WHOAMI_URL, headers=headers, timeout=timeout)
        who_resp.raise_for_status()
        who = who_resp.json()

        credits_resp = requests.get(HF_CREDITS_URL, headers=headers, timeout=timeout)
        credits_data = credits_resp.json() if credits_resp.ok else {}

        usage_resp = requests.get(
            HF_USAGE_URL,
            params={"startDate": start_s, "endDate": now_s},
            headers=headers,
            timeout=timeout,
        )
        usage_data = usage_resp.json() if usage_resp.ok else {}
        inf = (usage_data.get("usage") or {}).get("inferenceProviders") or {}

        balance_usd = _to_float(credits_data.get("balanceUsd"), 0.0)
        used_usd = _to_float(inf.get("usedNanoUsd"), 0.0) / 1e9
        included_usd = _to_float(inf.get("includedNanoUsd"), 0.0) / 1e9
        included_remaining = max(0.0, included_usd - used_usd)
        remaining_usd = round(balance_usd + included_remaining, 6)

        return {
            "username": who.get("name"),
            "is_pro": bool(who.get("isPro", False)),
            "billing_mode": credits_data.get("billingMode") or who.get("billingMode"),
            "balance_usd": balance_usd,
            "included_usd": included_usd,
            "used_usd": round(used_usd, 6),
            "remaining_usd": remaining_usd,
            "num_requests": inf.get("numRequests", 0),
            "period_end": inf.get("periodEnd"),
            "has_credits": remaining_usd > 0.0,
        }
    except (requests.exceptions.RequestException, ValueError):
        return None


def get_huggingface_models(
    free_only: bool = True,
    api_key: str | None = None,
    quota: dict[str, Any] | None = None,
    timeout: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch Hugging Face router text models annotated with credit/free status."""
    token = api_key or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        return [], {"configured": False, "error": "HUGGINGFACEHUB_API_TOKEN not set"}

    if quota is None:
        quota = get_huggingface_quota(api_key=token, timeout=timeout)

    headers = {"Authorization": f"Bearer {token}"}
    try:
        response = requests.get(HF_ROUTER_MODELS_URL, headers=headers, timeout=timeout)
        response.raise_for_status()
        raw_models = response.json().get("data", [])
    except (requests.exceptions.RequestException, ValueError) as exc:
        return [], {"configured": True, "error": str(exc), "quota": quota}

    has_credits = bool((quota or {}).get("has_credits", False))
    remaining_usd = (quota or {}).get("remaining_usd", 0.0)
    used_usd = (quota or {}).get("used_usd", 0.0)
    total_usd = round(remaining_usd + used_usd, 6)

    models: list[dict[str, Any]] = []
    for raw in raw_models:
        arch = raw.get("architecture") or {}
        if "text" not in (arch.get("output_modalities") or []):
            continue

        live_providers = [
            p for p in raw.get("providers", []) if p.get("status") == "live"
        ]
        if not live_providers:
            continue

        has_free_provider = any(p.get("is_free") for p in live_providers)
        max_ctx = max((p.get("context_length") or 0) for p in live_providers) or None
        is_free_tier = has_free_provider

        if free_only and not has_free_provider and not has_credits:
            available = False
            reason = f"No free inference credits (${remaining_usd:.2f} balance)"
        elif has_free_provider or has_credits:
            available = True
            reason = None
        else:
            available = False
            reason = f"No inference credits (${remaining_usd:.2f} balance)"

        label = (
            "Free provider available"
            if has_free_provider
            else f"${remaining_usd:.2f} credits left"
        )
        model_quota = _build_quota_info(
            used=used_usd,
            limit=total_usd if total_usd > 0 else 0.0,
            remaining=remaining_usd,
            unit="usd",
            resets=(quota or {}).get("period_end"),
            label=label,
            supported=quota is not None,
        )

        models.append(
            _build_model_entry(
                provider="huggingface",
                model_id=raw["id"],
                name=raw["id"],
                context_length=max_ctx,
                input_modalities=arch.get("input_modalities") or ["text"],
                is_free_tier=is_free_tier,
                available=available,
                availability_reason=reason,
                quota=model_quota,
            )
        )

    provider_status = {
        "configured": True,
        "error": None,
        "quota_supported": quota is not None,
        "quota": quota,
        "models_count": len(models),
    }
    return models, provider_status


# ── OpenAI ────────────────────────────────────────────────────────────────────


def _is_openai_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(pattern in lowered for pattern in _OPENAI_NON_CHAT_PATTERNS)


def get_openai_models(
    free_only: bool = True,
    api_key: str | None = None,
    timeout: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch OpenAI chat models. OpenAI has no free tier and no balance endpoint for standard keys."""
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        return [], {"configured": False, "error": "OPENAI_API_KEY not set"}

    headers = {"Authorization": f"Bearer {key}"}
    try:
        response = requests.get(OPENAI_MODELS_URL, headers=headers, timeout=timeout)
        response.raise_for_status()
        raw_models = response.json().get("data", [])
    except (requests.exceptions.RequestException, ValueError) as exc:
        return [], {"configured": True, "error": str(exc)}

    quota_template = _build_quota_info(
        used=None,
        limit=None,
        remaining=None,
        unit="usd",
        resets=None,
        label="Paid API (balance requires Admin key)",
        supported=False,
    )

    models: list[dict[str, Any]] = []
    for raw in sorted(raw_models, key=lambda m: m.get("id", "")):
        model_id = raw.get("id", "")
        if not model_id or not _is_openai_chat_model(model_id):
            continue

        available = not free_only
        reason = "Paid API (no free tier)" if free_only else None
        models.append(
            _build_model_entry(
                provider="openai",
                model_id=model_id,
                name=model_id,
                context_length=None,
                input_modalities=["text"],
                is_free_tier=False,
                available=available,
                availability_reason=reason,
                quota=dict(quota_template),
            )
        )

    provider_status = {
        "configured": True,
        "error": None,
        "quota_supported": False,
        "quota_note": "Standard API key cannot query org spend; rate limits appear in chat response headers.",
        "models_count": len(models),
    }
    return models, provider_status


# ── Unified Aggregator & On-Demand Probe ──────────────────────────────────────


def get_all_models_availability(
    free_only: bool = True,
    providers: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate available & unavailable models and quota status across configured providers."""
    selected = set(providers or ["openrouter", "google", "huggingface", "openai"])

    tasks = {
        "openrouter": lambda: get_openrouter_models(free_only=free_only),
        "google": lambda: get_google_availability(),
        "huggingface": lambda: get_huggingface_models(free_only=free_only),
        "openai": lambda: get_openai_models(free_only=free_only),
    }

    provider_statuses: dict[str, Any] = {}
    available_models: list[dict[str, Any]] = []
    unavailable_models: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=len(selected) or 1) as pool:
        futures = {
            name: pool.submit(fn)
            for name, fn in tasks.items()
            if name in selected
        }
        for name, future in futures.items():
            models, status = future.result()
            provider_statuses[name] = status
            for model in models:
                if model["available"]:
                    available_models.append(model)
                else:
                    unavailable_models.append(model)

    return {
        "available_models": available_models,
        "unavailable_models": unavailable_models,
        "providers": provider_statuses,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def _extract_ratelimit_headers(headers: requests.structures.CaseInsensitiveDict) -> dict[str, str]:
    return {
        k.lower(): v
        for k, v in headers.items()
        if "ratelimit" in k.lower() or "retry-after" in k.lower()
    }


def probe_model(provider: str, model_id: str, timeout: int = 25) -> dict[str, Any]:
    """Test a single model with a minimal 1-token request to check live usability and headers.

    Marks the model unavailable in the local cooldown registry on 429, 403, or 404.
    """
    if provider == "google":
        result = probe_google_model(model_id, timeout=timeout)
        status = result.get("status_code")
        if result.get("ok"):
            clear_model_cooldown(provider, model_id)
        elif status == 429:
            mark_model_exhausted(
                provider,
                model_id,
                cooldown_seconds=result.get("retry_after_seconds") or 60,
                reason="Google 429 quota/rate limit",
            )
        elif status in (403, 404):
            mark_model_exhausted(
                provider,
                model_id,
                cooldown_seconds=86400,
                reason=f"Google HTTP {status}: unavailable for this key",
            )
        return result

    endpoints = {
        "openrouter": (
            "https://openrouter.ai/api/v1/chat/completions",
            os.getenv("OPENROUTER_API_KEY"),
        ),
        "huggingface": (
            "https://router.huggingface.co/v1/chat/completions",
            os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        ),
        "openai": (
            "https://api.openai.com/v1/chat/completions",
            os.getenv("OPENAI_API_KEY"),
        ),
    }

    if provider not in endpoints:
        return {"provider": provider, "id": model_id, "ok": False, "error": f"Unknown provider: {provider}"}

    url, key = endpoints[provider]
    if not key:
        return {"provider": provider, "id": model_id, "ok": False, "error": f"API key not set for {provider}"}

    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
            },
            timeout=timeout,
        )
        rl_headers = _extract_ratelimit_headers(response.headers)
        if response.ok:
            clear_model_cooldown(provider, model_id)
            return {
                "provider": provider,
                "id": model_id,
                "ok": True,
                "status_code": response.status_code,
                "rate_limit_headers": rl_headers,
                "error": None,
            }

        err_text = response.text[:300]
        if response.status_code == 429:
            retry_s = int(rl_headers.get("retry-after", 60)) if str(rl_headers.get("retry-after", "")).isdigit() else 60
            mark_model_exhausted(provider, model_id, cooldown_seconds=retry_s, reason=f"{provider} 429 rate limit")
        elif response.status_code in (402, 403, 404):
            mark_model_exhausted(
                provider,
                model_id,
                cooldown_seconds=3600,
                reason=f"{provider} HTTP {response.status_code}: unavailable",
            )
        return {
            "provider": provider,
            "id": model_id,
            "ok": False,
            "status_code": response.status_code,
            "rate_limit_headers": rl_headers,
            "error": err_text,
        }
    except requests.exceptions.RequestException as exc:
        return {"provider": provider, "id": model_id, "ok": False, "status_code": None, "error": str(exc)}


if __name__ == "__main__":
    import pprint

    summary = get_all_models_availability(free_only=True)
    print("=== PROVIDER STATUS ===")
    pprint.pprint(summary["providers"], width=120)
    print(f"\n=== AVAILABLE FREE-TIER MODELS ({len(summary['available_models'])}) ===")
    for m in summary["available_models"]:
        print(f"  [{m['provider']}] {m['id']} — {m['name']} | {m['quota']['label']}")
    print(f"\n=== UNAVAILABLE / PAID MODELS ({len(summary['unavailable_models'])}) ===")
    by_provider: dict[str, int] = {}
    for m in summary["unavailable_models"]:
        by_provider[m["provider"]] = by_provider.get(m["provider"], 0) + 1
    for prov, cnt in by_provider.items():
        sample = next(m for m in summary["unavailable_models"] if m["provider"] == prov)
        print(f"  [{prov}] {cnt} models unavailable (e.g. {sample['id']}: {sample['availability_reason']})")
