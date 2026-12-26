from unittest.mock import MagicMock
from bot import get_dynamic_flash_models


def _mk(name, actions=None):
    m = MagicMock()
    m.name = f"models/{name}"
    m.supported_actions = ["generateContent"] if actions is None else actions
    return m


def test_get_dynamic_flash_models_deduplication(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_OVERRIDE", raising=False)
    client = MagicMock()
    client.models.list.return_value = [
        _mk("gemini-2.5-flash"),
        _mk("gemini-3.7-flash"),
        _mk("gemini-3-flash-preview"),
        _mk("gemini-4-carbon"),
        _mk("gemini-4-titanium"),
        _mk("gemini-3.5-flash-lite"),
        _mk("gemini-3.8-flash"),
        _mk("gemini-3.8-flash"),
        _mk("gemini-4-hydrogen"),
        _mk("gemini-4-helium"),
        _mk("gemini-3.6-flash"),
    ]

    models = get_dynamic_flash_models(client)
    assert len(models) <= 6
    assert len(models) == len(set(models))
    for excluded in ("gemini-4-carbon", "gemini-4-titanium", "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.7-flash"):
        assert excluded not in models
    assert models.index("gemini-4-helium") < models.index("gemini-4-hydrogen")
    assert models.index("gemini-4-hydrogen") < models.index("gemini-3.8-flash")
    assert models.index("gemini-3.8-flash") < models.index("gemini-3.5-flash-lite")


def test_latest_aliases_prioritized_first(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_OVERRIDE", raising=False)
    client = MagicMock()
    client.models.list.return_value = [
        _mk("gemini-4-helium"),
        _mk("gemini-4-hydrogen"),
        _mk("gemini-3.8-flash"),
        _mk("gemini-flash-lite-latest"),
        _mk("gemini-flash-latest"),
    ]

    models = get_dynamic_flash_models(client)
    assert models[0] == "gemini-flash-latest"
    assert models[1] == "gemini-flash-lite-latest"
    assert models.index("gemini-flash-lite-latest") < models.index("gemini-4-helium")


def test_helium_ranks_ahead_without_latest_and_excludes_flagships(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_OVERRIDE", raising=False)
    client = MagicMock()
    client.models.list.return_value = [
        _mk("gemini-4-titanium"),
        _mk("gemini-4-carbon"),
        _mk("gemini-3.8-pro"),
        _mk("gemini-3.8-flash"),
        _mk("gemini-4-hydrogen"),
        _mk("gemini-4-helium"),
    ]

    models = get_dynamic_flash_models(client)
    assert models[0] == "gemini-4-helium"
    assert models[1] == "gemini-4-hydrogen"
    assert models[2] == "gemini-3.8-flash"
    for excluded in ("gemini-4-titanium", "gemini-4-carbon", "gemini-3.8-pro"):
        assert excluded not in models


def test_discovery_failure_returns_fallback_starting_with_latest(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_OVERRIDE", raising=False)
    client = MagicMock()
    client.models.list.side_effect = RuntimeError("API unavailable")

    models = get_dynamic_flash_models(client)
    assert len(models) == 6
    assert models[0] == "gemini-flash-latest"
    assert models[1] == "gemini-flash-lite-latest"


def test_model_override_prepends_when_set(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL_OVERRIDE", "custom-model-a, custom-model-b")
    client = MagicMock()
    client.models.list.return_value = [
        _mk("gemini-flash-latest"),
        _mk("gemini-flash-lite-latest"),
        _mk("gemini-4-helium"),
    ]

    models = get_dynamic_flash_models(client)
    assert models[:2] == ["custom-model-a", "custom-model-b"]
    assert models[2:4] == ["gemini-flash-latest", "gemini-flash-lite-latest"]
    assert len(models) == 6

    # Unset -> Tier 1 -latest leads
    monkeypatch.delenv("GEMINI_MODEL_OVERRIDE", raising=False)
    models_default = get_dynamic_flash_models(client)
    assert models_default[:2] == ["gemini-flash-latest", "gemini-flash-lite-latest"]

