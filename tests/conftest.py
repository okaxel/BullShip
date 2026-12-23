"""Shared pytest fixtures for fast, completely offline BullShip tests."""

from collections.abc import Generator
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from app.bull_ship.app import create_app
from app.bull_ship.llm.manager import ModelManager


@pytest.fixture
def mock_graph() -> MagicMock:
    """Return a mock compiled LangGraph object with a configurable ``stream`` method."""
    graph = MagicMock()
    graph.stream.return_value = iter([])
    return graph


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch,
    mock_graph: MagicMock,
) -> Generator[TestClient, None, None]:
    """Yield a FastAPI ``TestClient`` wired to a mocked LangGraph instance."""
    monkeypatch.setattr("app.bull_ship.app.build_graph", lambda: mock_graph)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def mock_config_set(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Prevent ``ModelManager`` from writing to ``data/BullShip.ini`` and restore state."""
    original_provider = ModelManager.get_active_provider()
    mock_setter = MagicMock()
    monkeypatch.setattr("app.bull_ship.llm.manager.config_set", mock_setter)
    yield mock_setter
    monkeypatch.setattr(ModelManager, "_active_provider", original_provider)


@pytest.fixture
def mock_status_deps(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Mock vector store, story dataset, and provider status lookups for ``/status``."""
    get_store_length = MagicMock(return_value=42)
    get_words = MagicMock(
        return_value={
            "adjective": ["asynchronous", "ephemeral"],
            "noun": ["pipeline", "hypervisor"],
            "verb": ["refactor", "escalate"],
        }
    )
    get_status = MagicMock(
        return_value={
            "dummy": {"ready": True, "type": "instant"},
            "online": {"ready": True, "type": "api"},
            "local_qwen": {
                "ready": False,
                "loaded_in_ram": False,
                "size_mb": 1120,
                "type": "local_gguf",
            },
        }
    )
    get_active_provider = MagicMock(return_value="dummy")

    monkeypatch.setattr("app.bull_ship.routes.setup.get_store_length", get_store_length)
    monkeypatch.setattr("app.bull_ship.routes.setup.get_words", get_words)
    monkeypatch.setattr(ModelManager, "get_status", get_status)
    monkeypatch.setattr(ModelManager, "get_active_provider", get_active_provider)

    return SimpleNamespace(
        get_store_length=get_store_length,
        get_words=get_words,
        get_status=get_status,
        get_active_provider=get_active_provider,
    )
