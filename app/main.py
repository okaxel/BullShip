#!/usr/bin/env python3
"""
BullShip main entry point
"""
from uvicorn import run as uvicorn_run

from app.bull_ship.app import create_app
from app.bull_ship.llm.manager import ModelManager
from app.bull_ship.rag.seed import check_and_seed_vector_store


def main() -> None:
    """Entry point for the BullShip application.

    This function creates the FastAPI app instance and runs the Uvicorn server.
    """

    check_and_seed_vector_store()  # Ensure the vector store is seeded before starting the app
    ModelManager.initialize() # Active provider is set from config (persistency)
    app = create_app()
    uvicorn_run(app, reload=False, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
