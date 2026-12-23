from asyncio import get_running_loop
from datetime import datetime, timezone
from typing import Any, Dict, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.bull_ship.globals import STORY_CATEGORIES
from app.bull_ship.llm.manager import ModelManager
from app.bull_ship.llm.local import get_model_path, is_model_downloaded
from app.bull_ship.rag.store import get_store_length
from app.bull_ship.story.text import get_words


class DownloadModelRequest(BaseModel):
    """Request model for downloading the local LLM model to be used by the BullShip agent."""

    model: Literal['local_qwen', 'local_smol']


class SetModelRequest(BaseModel):
    """Request model for setting the LLM model to be used by the BullShip agent."""

    model: Literal['online', 'dummy', 'local_qwen', 'local_smol']


class SetupResponse(BaseModel):
    """Generic response model for setup requests except of status"""

    results: str | None = Field(default=None, description="Contains action response or null if failed.")
    error: str | None = Field(default=None, description="Contains error message in case of an error.")


class StatusResponse(BaseModel):
    """Response model for status requests"""

    timestamp: datetime = Field(
        ...,
        description="ISO 8601 timestamp when the status was recorded."
    )
    states: Dict[str, str | Any] = Field(
        ...,
        description="Mapping of component names to their current state."
    )


setup_router = APIRouter(prefix="/setup", tags=["setup"])


@setup_router.post(
    "/download_model",
    response_model=SetupResponse,
    summary="Endpoint to download a local model",
)
async def download_model(request: Request, payload: DownloadModelRequest) -> SetupResponse:
    """Downloads a supported local model into the local model cache.

    Offloads `get_model_path` (which wraps `hf_hub_download`) to the
    application's worker executor so blocking file downloads do not stall
    the FastAPI event loop.

    Args:
        request: The incoming FastAPI request providing access to the worker
            executor (`app.state.executor`).
        payload: The validated request body specifying the local model to download.

    Returns:
        A `SetupResponse` with `results` indicating whether the model was already
        cached or newly downloaded, or `error` if the operation fails.
    """

    executor = request.app.state.executor
    loop = get_running_loop()
    try:
        if is_model_downloaded(payload.model):
            return SetupResponse(results=f"Model '{payload.model}' is already downloaded.")
        await loop.run_in_executor(executor, get_model_path, payload.model)
    except Exception as e:
        return SetupResponse(error=f"Failed to download model '{payload.model}': {e}")
    return SetupResponse(results=f"Model '{payload.model}' downloaded successfully.")


@setup_router.post(
    "/set_model",
    response_model=SetupResponse,
    summary="Endpoint to set the active model",
)
async def set_model(request: Request, payload: SetModelRequest) -> SetupResponse:
    """Sets the active LLM provider used by the BullShip agent.

    Updates `ModelManager` with the requested provider identifier and returns
    a `SetupResponse` indicating success or the failure message.

    Args:
        request: The incoming FastAPI request object.
        payload: The validated request body specifying the target model provider.

    Returns:
        A `SetupResponse` with `results` populated on success, or `error`
        populated with the exception details if switching fails.
    """

    try:
        ModelManager.set_active_provider(payload.model)
    except Exception as e:
        return SetupResponse(error=f"Failed to set model to '{payload.model}': {e}")
    return SetupResponse(results=f"Model set to {payload.model} successfully.")


@setup_router.get(
    "/status",
    response_model=StatusResponse,
    summary="Status information endpoint"
)
async def status_check():
    """Returns a snapshot of the application's current database and LLM readiness status.

    Collects the BOFH vector store size, validates story dataset category
    completeness and item counts, and reports the availability, type, and active
    selection of all configured LLM providers.

    Returns:
        A `StatusResponse` containing the current UTC timestamp and a dictionary
        mapping status metric labels to their current values.
    """

    states = {}
    states['BOFH database length'] = get_store_length()
    words = get_words()
    if len(words) == len(STORY_CATEGORIES) and all(c in words for c in STORY_CATEGORIES):
        states['story database categories'] = "All categories appear in the database."
    else:
        states['story database categories'] = "Some categories are missing."
    for category in sorted(words.keys()):
        states[f"count of {category}s in the story dataset"] = len(words[category])
    for key, value in ModelManager.get_status().items():
        states[f'LLM {key} availability'] = value['ready']
        states[f'LLM {key} type'] = value['type']
    states['Active LLM model'] = ModelManager.get_active_provider()
    return StatusResponse(
        timestamp=datetime.now(timezone.utc),
        states=states
    )
