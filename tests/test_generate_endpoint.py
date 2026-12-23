"""Tests for the ``POST /api/generate`` SSE streaming endpoint."""

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage


def test_generate_streams_sse_events(
    client: TestClient,
    mock_graph: MagicMock,
) -> None:
    chunks = [
        "Starting workflow",
        {"step": "RAG search", "message": "3 excuses found."},
        {"step": "finalize", "message": "Blame the upstream DNS cache."},
    ]
    mock_graph.stream.return_value = iter(chunks)

    response = client.post(
        "/api/generate",
        json={"messages": ["The deployment broke again."]},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    expected = (
        "data: Starting workflow\n\n"
        f"data: {json.dumps(chunks[1])}\n\n"
        f"data: {json.dumps(chunks[2])}\n\n"
    )
    assert response.text == expected

    mock_graph.stream.assert_called_once()
    call_args, call_kwargs = mock_graph.stream.call_args
    assert call_kwargs["stream_mode"] == "custom"
    assert call_args[0]["messages"] == [HumanMessage(content="The deployment broke again.")]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"messages": []},
        {"messages": "not-a-list"},
        {"messages": [123]},
    ],
)
def test_generate_rejects_invalid_payloads(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post("/api/generate", json=payload)

    assert response.status_code == 422
