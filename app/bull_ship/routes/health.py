from datetime import datetime, timezone
from typing import Dict, Literal

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.bull_ship.llm.manager import ModelManager
from app.bull_ship.rag.store import get_store_length
from app.bull_ship.story.text import is_dataset_healthy


health_router = APIRouter(tags=["Health check"])


class ComponentStatus(BaseModel):
    """Model for status information about a component's health"""

    status: Literal["up", "down"]
    detail: str | None = None


class HealthResponse(BaseModel):
    """Response model for health requests"""

    status: Literal["healthy", "unhealthy"]
    timestamp: str
    checks: dict[str, ComponentStatus]


async def _check_data_sources() -> Dict[str, ComponentStatus]:
    """Check data source existence
    
    Returns:
        Dict[str, ComponentStatus]: Health state records of the BOFH vector
        data store and the random words dataset.
    """
    
    checks = {}
    if get_store_length() > 0:
        checks["vector_store"] = ComponentStatus(status="up")
    else:
        checks["vector_store"] = ComponentStatus(status="down", detail="Vector store is empty or not initialized.")
    if is_dataset_healthy():
        checks["dataset"] = ComponentStatus(status="up")
    else:
        checks["dataset"] = ComponentStatus(status="down", detail="Dataset is not healthy or not initialized.")
    return checks


@health_router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    summary="Health Check Endpoint",
)
async def health_check(request: Request):
    """Check overall system health

    Arguments:
        request (Request): The FastAPI request object.

    Returns:
        HealthResponse: The state of the system.
    """

    checks = await _check_data_sources()
    for key, value in ModelManager.get_status().items():
        checks[key] = ComponentStatus(status="up" if value["ready"] else "down",
                                      detail=None if value["ready"] else f"Model {key} not ready")
    # This is a simple health check that considers the service healthy if at least one component is up.
    # In a production scenario, you might want to implement more sophisticated logic based on your requirements.
    is_healthy = any(c.status == "up" for c in checks.values())
    payload = HealthResponse(
        status="healthy" if is_healthy else "unhealthy",
        timestamp=datetime.now(timezone.utc).isoformat(),
        checks=checks,
    )

    return JSONResponse(
        status_code=status.HTTP_200_OK if is_healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )
