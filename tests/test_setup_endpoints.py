"""Tests for the ``/api/setup`` endpoints."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.bull_ship.llm.manager import ModelManager


def test_status_returns_expected_keys(
    client: TestClient,
    mock_status_deps,
) -> None:
    response = client.get("/api/setup/status")

    assert response.status_code == 200
    body = response.json()
    assert "timestamp" in body
    assert "states" in body

    states = body["states"]
    assert states["Active LLM model"] == "dummy"
    assert states["BOFH database length"] == 42
    assert states["story database categories"] == "All categories appear in the database."
    assert states["count of adjectives in the story dataset"] == 2
    assert states["LLM dummy availability"] is True
    assert states["LLM local_qwen availability"] is False


def test_set_model_valid_provider_succeeds(
    client: TestClient,
    mock_config_set: MagicMock,
) -> None:
    response = client.post("/api/setup/set_model", json={"model": "dummy"})

    assert response.status_code == 200
    body = response.json()
    assert body["error"] is None
    assert body["results"] == "Model set to dummy successfully."
    assert ModelManager.get_active_provider() == "dummy"
    mock_config_set.assert_called_once_with("llm", "active_provider", "dummy")


def test_set_model_invalid_provider_returns_422(client: TestClient) -> None:
    response = client.post("/api/setup/set_model", json={"model": "invalid_provider"})

    assert response.status_code == 422


def test_set_model_manager_exception_returns_error_response(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_setter = MagicMock(side_effect=RuntimeError("config write failed"))
    monkeypatch.setattr(ModelManager, "set_active_provider", mock_setter)

    response = client.post("/api/setup/set_model", json={"model": "dummy"})

    assert response.status_code == 200
    body = response.json()
    assert body["results"] is None
    assert body["error"] == "Failed to set model to 'dummy': config write failed"


def test_download_model_already_downloaded(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_is_downloaded = MagicMock(return_value=True)
    mock_get_path = MagicMock()
    monkeypatch.setattr("app.bull_ship.routes.setup.is_model_downloaded", mock_is_downloaded)
    monkeypatch.setattr("app.bull_ship.routes.setup.get_model_path", mock_get_path)

    response = client.post("/api/setup/download_model", json={"model": "local_smol"})

    assert response.status_code == 200
    body = response.json()
    assert body["error"] is None
    assert body["results"] == "Model 'local_smol' is already downloaded."
    mock_is_downloaded.assert_called_once_with("local_smol")
    mock_get_path.assert_not_called()


def test_download_model_fresh_download(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_is_downloaded = MagicMock(return_value=False)
    mock_get_path = MagicMock(return_value="/fake/cache/qwen.gguf")
    monkeypatch.setattr("app.bull_ship.routes.setup.is_model_downloaded", mock_is_downloaded)
    monkeypatch.setattr("app.bull_ship.routes.setup.get_model_path", mock_get_path)

    response = client.post("/api/setup/download_model", json={"model": "local_qwen"})

    assert response.status_code == 200
    body = response.json()
    assert body["error"] is None
    assert body["results"] == "Model 'local_qwen' downloaded successfully."
    mock_is_downloaded.assert_called_once_with("local_qwen")
    mock_get_path.assert_called_once_with("local_qwen")


def test_download_model_error_path(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_is_downloaded = MagicMock(return_value=False)
    mock_get_path = MagicMock(side_effect=RuntimeError("hub unavailable"))
    monkeypatch.setattr("app.bull_ship.routes.setup.is_model_downloaded", mock_is_downloaded)
    monkeypatch.setattr("app.bull_ship.routes.setup.get_model_path", mock_get_path)

    response = client.post("/api/setup/download_model", json={"model": "local_qwen"})

    assert response.status_code == 200
    body = response.json()
    assert body["results"] is None
    assert body["error"] == "Failed to download model 'local_qwen': hub unavailable"
