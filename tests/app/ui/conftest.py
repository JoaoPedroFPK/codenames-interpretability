"""UI tests run on the synthetic mock unless a test asks for the real bundle."""

import os

import pytest

pytest.importorskip("dash")
pytest.importorskip("dash_mantine_components")

from codenames.app.ui import data  # noqa: E402


@pytest.fixture(autouse=True)
def mock_source(monkeypatch):
    monkeypatch.setenv("CN_APP_SOURCE", "mock")
    data.reset()
    yield
    data.reset()


def real_bundle_present() -> bool:
    try:
        from codenames.app import store
    except Exception:
        return False
    return os.path.exists(os.path.join(store.root(), "manifest.json"))
