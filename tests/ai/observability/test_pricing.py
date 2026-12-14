import ai.observability.pricing as pricing


def test_parse_prices_skips_malformed_models():
    payload = {
        "data": [
            {"id": "a", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
            {"id": "b", "pricing": {"prompt": "n/a"}},
            {"id": "c"},
        ]
    }
    assert pricing.parse_prices(payload) == {"a": (0.000001, 0.000002)}


def test_cost_usd_known_and_unknown_model():
    prices = {"a": (0.000001, 0.000002)}
    assert pricing.cost_usd("a", 1000, 500, prices) == 0.002
    assert pricing.cost_usd("zzz", 1000, 500, prices) is None


def test_get_prices_fetches_once(monkeypatch):
    calls = []
    monkeypatch.setattr(pricing, "_prices", None)
    monkeypatch.setattr(pricing, "_fetch_prices", lambda: calls.append(1) or {"a": (1.0, 1.0)})
    assert pricing.get_prices() == pricing.get_prices() == {"a": (1.0, 1.0)}
    assert calls == [1]
