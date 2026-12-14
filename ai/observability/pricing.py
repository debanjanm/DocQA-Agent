"""Per-token model prices, read once from OpenRouter's public model list.

``GET {openrouter_base_url}/models`` needs no API key and lists each model's USD price per
prompt and per completion token. Prices are fetched on first use and cached for the process.
If the lookup is off or fails, costs are reported as unknown (None) rather than guessed.
"""

import logging
import threading

import requests

from ai.config import get_settings

logger = logging.getLogger(__name__)

# ── Cache ────────────────────────────────────────────────────────────────────

# model id -> (USD per input token, USD per output token)
Prices = dict[str, tuple[float, float]]

_prices: Prices | None = None
_lock = threading.Lock()


def parse_prices(payload: dict) -> Prices:
    """Turn OpenRouter's ``/models`` JSON into ``{model_id: (input_price, output_price)}``."""
    out: Prices = {}
    for model in payload.get("data", []):
        pricing = model.get("pricing") or {}
        try:
            out[model["id"]] = (float(pricing["prompt"]), float(pricing["completion"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _fetch_prices() -> Prices:
    settings = get_settings()
    if not settings.pricing_lookup:
        return {}
    try:
        resp = requests.get(f"{settings.openrouter_base_url}/models", timeout=10)
        resp.raise_for_status()
        prices = parse_prices(resp.json())
        logger.info("loaded prices for %d models", len(prices))
        return prices
    except (requests.RequestException, ValueError) as exc:
        logger.warning("model price lookup failed, costs will show as unknown: %s", exc)
        return {}


def get_prices() -> Prices:
    """Return the cached price table, fetching it on first call."""
    global _prices
    with _lock:
        if _prices is None:
            _prices = _fetch_prices()
        return _prices


# ── Cost ─────────────────────────────────────────────────────────────────────


def cost_usd(model: str, input_tokens: int, output_tokens: int, prices: Prices | None = None) -> float | None:
    """USD cost of one call, or None when the model's price is unknown."""
    table = prices if prices is not None else get_prices()
    price = table.get(model)
    if price is None:
        return None
    return round(input_tokens * price[0] + output_tokens * price[1], 8)
