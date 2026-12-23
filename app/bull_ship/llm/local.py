from os import sep as os_sep
from os.path import isfile

from huggingface_hub import hf_hub_download

from app.bull_ship.globals import FOLDER_MODEL_CACHE


LOCAL_MODELS_META = {
    "local_qwen": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "chat_format": "chatml",
        "size_mb": 1120,
    },
    "local_smol": {
        "repo_id": "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
        "filename": "smollm2-360m-instruct-q8_0.gguf",
        "chat_format": "chatml",
        "size_mb": 386,
    },
}


def get_model_path(model_name: str) -> str:
    """Downloads a supported local model from Hugging Face Hub and returns its local path.

    Looks up the model's repository ID and filename in `LOCAL_MODELS_META` and
    downloads the file into `FOLDER_MODEL_CACHE` (or returns the cached path if
    already present).

    Args:
        model_name: The identifier key of the model to retrieve, matching an entry
            in `LOCAL_MODELS_META`.

    Returns:
        The local filesystem path to the downloaded model file.

    Raises:
        ValueError: If `model_name` is not found in `LOCAL_MODELS_META`.
    """

    if model_name not in LOCAL_MODELS_META:
        raise ValueError(f'The model "{model_name}" is not supported or non-existing.')
    meta = LOCAL_MODELS_META[model_name]
    local_files_only = isfile(f'{FOLDER_MODEL_CACHE}{os_sep}{meta["filename"]}')
    return hf_hub_download(repo_id=meta["repo_id"], filename=meta["filename"],
                           local_dir=FOLDER_MODEL_CACHE,
                           local_files_only=local_files_only)


def is_model_downloaded(model_name: str) -> bool:
    """Checks whether a supported local model already exists in the local cache.

    Args:
        model_name: The identifier key of the model to check, matching an entry
            in `LOCAL_MODELS_META`.

    Returns:
        True if the model file is already present in `FOLDER_MODEL_CACHE`,
        False otherwise.

    Raises:
        ValueError: If `model_name` is not found in `LOCAL_MODELS_META`.
    """

    if model_name not in LOCAL_MODELS_META:
        raise ValueError(f'The model "{model_name}" is not supported or non-existing.')
    meta = LOCAL_MODELS_META[model_name]
    return isfile(f'{FOLDER_MODEL_CACHE}{os_sep}{meta["filename"]}')