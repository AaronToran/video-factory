import pytest


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Tests never see the user's keys, never spend, and never write into the real data folder."""
    import os

    for key in list(os.environ):
        if key.startswith("VF_") or key in ("OPENROUTER_API_KEY", "ELEVENLABS_API_KEY", "OPENRELAY_API_KEY"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("VF_ENV_FILE", str(tmp_path / "none.env"))
    monkeypatch.setenv("VF_DATA_DIR", str(tmp_path / "data"))
