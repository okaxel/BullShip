"""BullShip package
"""

from asyncio import get_running_loop, AbstractEventLoop
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from os import sep as os_sep

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.bull_ship.graph.provider import build_graph
from app.bull_ship.routes.generate import generate_router
from app.bull_ship.routes.health import health_router
from app.bull_ship.routes.setup import setup_router
from app.bull_ship.routes.story import story_router


def create_app() -> FastAPI:
    """Create FastAPI app instance."""

    app = FastAPI(
        title="BullShip",
        description="A simple API for BullShip.",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan
    )
    # Add middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False, # looks weird but is required for some browsers to allow CORS requests
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # GZip middleware is also quite common but it's complicated to manage together with StreamingResponse
    # Add routes
    app.include_router(generate_router, prefix="/api")
    app.include_router(health_router, prefix="/api")
    app.include_router(story_router, prefix="/api")
    app.include_router(setup_router, prefix="/api")
    # Add static file service
    app.mount("/", StaticFiles(directory="static", html=True), name="frontend")
    return app


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for FastAPI app.

    This function is used to manage the lifespan of the FastAPI application,
    allowing for setup and teardown operations.

    Args:
        app (FastAPI): The FastAPI application instance.
    """

    app.state.executor = ThreadPoolExecutor(max_workers=10,
                                            thread_name_prefix="bullship-worker")
    app.state.graph = build_graph()
    yield
    app.state.executor.shutdown(wait=True, cancel_futures=True)