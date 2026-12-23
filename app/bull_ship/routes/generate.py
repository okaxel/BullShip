from asyncio import get_running_loop, Queue
from json import dumps as json_dumps
from typing import AsyncGenerator, List

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Request model for generating text."""

    messages: List[str] = Field(..., min_length=1)


generate_router = APIRouter(tags=["Chat"])


@generate_router.post("/generate", summary="Generate with LangGraph Status Stream")
async def generate(request: Request, payload: GenerateRequest) -> StreamingResponse:
    """Streams custom LangGraph execution events as Server-Sent Events (SSE).

    Runs the compiled LangGraph workflow in a background executor thread with
    `stream_mode="custom"` and forwards each emitted event chunk through an
    async queue to the client as `text/event-stream` messages.

    Args:
        request: The incoming FastAPI request providing access to the compiled
            graph (`app.state.graph`) and worker executor (`app.state.executor`).
        payload: The validated request body containing the conversation messages
            used to initialize the graph state.

    Returns:
        A `StreamingResponse` yielding SSE-formatted (`data: <payload>\\n\\n`)
        progress events until graph execution completes or raises an error.
    """

    graph: CompiledStateGraph = request.app.state.graph
    executor = request.app.state.executor
    loop = get_running_loop()
    input_state = {
        "messages": [HumanMessage(content=msg) for msg in payload.messages]
    }

    async def event_stream() -> AsyncGenerator[str, None]:
        queue: Queue[object] = Queue()
        sentinel = object()

        def _run_graph() -> None:
            try:
                for chunk in graph.stream(input_state, stream_mode="custom"):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, sentinel)

        loop.run_in_executor(executor, _run_graph)

        while True:
            item = await queue.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            data = item if isinstance(item, str) else json_dumps(item)
            yield f"data: {data}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
