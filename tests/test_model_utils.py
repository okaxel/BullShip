"""Unit tests for local model path resolution in ``app.bull_ship.llm.local``."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.bull_ship.llm.local import LOCAL_MODELS_META, get_model_path


def test_get_model_path_unsupported_model_raises_value_error() -> None:
    with pytest.raises(ValueError, match="not supported or non-existing"):
        get_model_path("unknown_model")


def test_get_model_path_cached_file_uses_local_files_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_key = "local_smol"
    meta = LOCAL_MODELS_META[model_key]
    cached_file = tmp_path / meta["filename"]
    cached_file.write_bytes(b"fake-gguf")

    mock_download = MagicMock(return_value=str(cached_file))
    monkeypatch.setattr("app.bull_ship.llm.local.FOLDER_MODEL_CACHE", str(tmp_path))
    monkeypatch.setattr("app.bull_ship.llm.local.hf_hub_download", mock_download)

    result = get_model_path(model_key)

    assert result == str(cached_file)
    mock_download.assert_called_once_with(
        repo_id=meta["repo_id"],
        filename=meta["filename"],
        local_dir=str(tmp_path),
        local_files_only=True,
    )


def test_get_model_path_missing_file_calls_hf_hub_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_key = "local_qwen"
    meta = LOCAL_MODELS_META[model_key]
    downloaded_path = str(tmp_path / meta["filename"])

    mock_download = MagicMock(return_value=downloaded_path)
    monkeypatch.setattr("app.bull_ship.llm.local.FOLDER_MODEL_CACHE", str(tmp_path))
    monkeypatch.setattr("app.bull_ship.llm.local.hf_hub_download", mock_download)

    result = get_model_path(model_key)

    assert result == downloaded_path
    mock_download.assert_called_once_with(
        repo_id=meta["repo_id"],
        filename=meta["filename"],
        local_dir=str(tmp_path),
        local_files_only=False,
    )
