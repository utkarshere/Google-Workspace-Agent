import asyncio
import json
from typing import Any, Iterable, Optional

import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI
from agents.orchestrator.core import get_agent

from api.chat_router import UPDATE_MESSAGES


class _ChunkObj:
    """Helper to simulate an object with `.content` attribute."""

    def __init__(self, content: str):
        self.content = content


class _DummyOrchestrator:
    """Orchestrator with an async generator emitting provided events."""

    def __init__(self, events: Iterable[dict[str, Any]]):
        self._events = list(events)

    async def astream_events(self, *_args, **_kwargs):
        for ev in self._events:
            await asyncio.sleep(0)
            yield ev


class _RaisingOrchestrator:
    """
    Orchestrator that raises either immediately or after one progress event (mid-stream).
    """

    def __init__(self, when: str = "immediate"):
        self.when = when

    async def astream_events(self, *_args, **_kwargs):
        await asyncio.sleep(0)
        if self.when == "mid":
            yield {
                "event": "on_chain_start",
                "metadata": {"langgraph_node": "email_manage"},
                "data": {},
            }
            await asyncio.sleep(0)
            raise RuntimeError("Orchestrator failure (mid)")
        else:
            raise RuntimeError("Orchestrator failure (immediate)")
        if False:  # pragma: no cover (keep async generator type)
            yield {}


@pytest.fixture()
def mock_orchestrator(fast_api_app: FastAPI, request):
    """
    Parametrizable fixture that overrides get_agent.
      - {"mode": "success", "events": [...]} -> streams given events
      - {"mode": "raises", "when": "immediate"|"mid"}
    """
    params: dict[str, Any] = getattr(request, "param", None) or {}

    mode = params.get("mode", "success")
    if mode == "raises":
        when = params.get("when", "immediate")
        orch = _RaisingOrchestrator(when=when)
    else:
        events = params.get("events", [])
        orch = _DummyOrchestrator(events)

    def _fake_get_agent():
        return orch

    fast_api_app.dependency_overrides[get_agent] = _fake_get_agent
    yield _fake_get_agent
    fast_api_app.dependency_overrides.pop(get_agent, None)


def build_progress_node_event(node_name: str) -> dict[str, Any]:
    return {
        "event": "on_chain_start",
        "metadata": {"langgraph_node": node_name},
        "data": {},
    }


def build_tool_start_event(
    tool_name: str, node_name: Optional[str] = None
) -> dict[str, Any]:
    meta = {"langgraph_node": node_name} if node_name else {}
    return {"event": "on_tool_start", "name": tool_name, "metadata": meta, "data": {}}


def build_chat_stream_event(content: str, as_object: bool = False) -> dict[str, Any]:
    chunk = _ChunkObj(content) if as_object else {"content": content}
    return {
        "event": "on_chat_model_stream",
        "metadata": {"langgraph_node": "orchestrator_output"},
        "data": {"chunk": chunk},
    }


def _collect_sse_data_lines(response):
    """
    Collect 'data: {...}' SSE lines from a TestClient streaming response.
    Returns a list of dicts parsed from JSON.
    """
    out = []
    for raw in response.iter_lines():
        if not raw:
            continue
        if raw.startswith("data: "):
            payload = raw[len("data: ") :]
            out.append(json.loads(payload))
    return out


# ---------------------- NO ACCOUNTS (message cases) ----------------------


@pytest.mark.parametrize(
    "case",
    [
        ("",),  # empty string
        ("   ",),  # whitespace
        ("??????????",),  # punctuation
        ("a" * 10000,),  # very long
        (None,),  # None -> coerced to ""
    ],
    ids=["empty", "spaces", "punctuation", "very_long", "none"],
)
@pytest.mark.parametrize(
    "mock_user_service",
    [[]],  # no accounts
    indirect=True,
)
@pytest.mark.parametrize(
    "mock_orchestrator",
    [{"mode": "success", "events": []}],  # not used in this path
    indirect=True,
)
def test_chat_stream_no_accounts_cases(
    api_client: TestClient,
    allow_all_api_keys,
    mock_user_service,
    mock_orchestrator,
    case,
):
    message = case[0] if case[0] is not None else ""  # avoid 422 for None
    body = {"username": "u1", "conversation_id": "c1", "message": message}
    headers = {"X-API-Key": "ok"}

    with api_client.stream("POST", "/chat", json=body, headers=headers) as resp:
        assert resp.status_code == 200
        events = _collect_sse_data_lines(resp)

    assert len(events) == 1
    assert events[0]["type"] == "progress"
    assert "no accounts" in events[0]["data"].lower()


# ---------------------- HAPPY PATH (message cases) ----------------------


@pytest.mark.parametrize(
    "case",
    [
        # (node_name, tool_name, chunk_as_object, message)
        ("email_manage", "GmailListThreads", False, ""),
        ("email_manage", "GmailListThreads", True, "   "),
        ("search_manage", "ContactsLookup", False, "??????????"),
        ("search_manage", "ContactsLookup", True, "a" * 10000),
        ("email_manage", "GmailListThreads", False, None),  # None -> coerced
    ],
    ids=[
        "email_gmail_dict_empty",
        "email_gmail_obj_spaces",
        "search_contacts_dict_punct",
        "search_contacts_obj_long",
        "email_gmail_dict_none",
    ],
)
@pytest.mark.parametrize(
    "mock_user_service",
    [["acc-1"]],  # has accounts
    indirect=True,
)
def test_chat_stream_happy_cases(
    api_client: TestClient,
    allow_all_api_keys,
    mock_user_service,
    mock_orchestrator,  # indirect param set below
    case,
):
    node_name, tool_name, chunk_as_object, message = case
    msg = message if message is not None else ""  # avoid 422

    chunk = {"content": "Hello from the model."}
    if chunk_as_object:
        chunk = type("Chunk", (), {"content": "Hello from the model."})()

    events = [
        build_progress_node_event(node_name),
        build_tool_start_event(tool_name, node_name),
        {
            "event": "on_chat_model_stream",
            "metadata": {"langgraph_node": "orchestrator_output"},
            "data": {"chunk": chunk},
        },
    ]

    # Bind orchestrator for this run
    from agents.orchestrator.core import get_agent

    def _fake_get_agent():
        return _DummyOrchestrator(events)

    api_client.app.dependency_overrides[get_agent] = _fake_get_agent

    body = {"username": "u1", "conversation_id": "c1", "message": msg}
    headers = {"X-API-Key": "ok"}

    with api_client.stream("POST", "/chat", json=body, headers=headers) as resp:
        assert resp.status_code == 200
        out = _collect_sse_data_lines(resp)

    assert len(out) == 3
    assert out[0]["type"] == "progress"
    assert out[0]["data"] == UPDATE_MESSAGES[node_name]
    assert out[1]["type"] == "progress"
    assert out[1]["data"].startswith(f"🔧 Using **{tool_name}**")
    assert out[2]["type"] == "content"
    assert out[2]["data"] == "Hello from the model."


# ---------------------- ERROR PATH (message cases) ----------------------


@pytest.mark.parametrize(
    "case",
    [
        ("immediate", ""),  # raise immediately
        ("immediate", "   "),
        ("immediate", "??????????"),
        ("mid", "a" * 10000),  # raise after one progress event
        ("mid", None),  # None -> coerced
    ],
    ids=["imm_empty", "imm_spaces", "imm_punct", "mid_long", "mid_none"],
)
@pytest.mark.parametrize(
    "mock_user_service",
    [["acc-1"]],
    indirect=True,
)
@pytest.mark.parametrize(
    "mock_orchestrator",
    [{"mode": "raises", "when": "immediate"}],  # default; we’ll override per case below
    indirect=True,
)
def test_chat_stream_error_cases(
    api_client: TestClient,
    allow_all_api_keys,
    mock_user_service,
    case,
):
    when, message = case
    msg = message if message is not None else ""

    # Install an orchestrator that raises according to 'when'
    from agents.orchestrator.core import get_agent

    def _fake_get_agent():
        return _RaisingOrchestrator(when=when)

    api_client.app.dependency_overrides[get_agent] = _fake_get_agent

    body = {"username": "u1", "conversation_id": "c1", "message": msg}
    headers = {"X-API-Key": "ok"}

    with api_client.stream("POST", "/chat", json=body, headers=headers) as resp:
        assert resp.status_code == 200
        out = _collect_sse_data_lines(resp)

    # With the updated generator, any exception becomes an SSE error event.
    # If 'mid', you'll see a progress first, then error; we assert on the last.
    assert out[-1]["type"] == "error"
    assert "an error occurred" in out[-1]["data"].lower()
