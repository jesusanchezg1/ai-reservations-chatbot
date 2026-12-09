"""End-to-end tests of /api/chat against a scripted fake of the Ollama chat API.

No model runs: an httpx MockTransport answers POST /api/chat with streamed
chunks (one JSON object per line), the same format Ollama sends. The whole loop
(stream -> tool call -> validation -> tool result -> final answer) runs offline
in a couple of seconds.
"""
from __future__ import annotations

import json
from datetime import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import ROOT, Settings
from app.main import create_app

from .conftest import NOW, next_weekday

FRI = next_weekday(NOW.date(), 4)
SESSION = "test-session-0001"
MODEL = "llama3.1:8b"


def chunk(message: dict, done: bool = False, **extra) -> dict:
    return {"model": MODEL, "created_at": "2026-12-08T18:00:00Z",
            "message": {"role": "assistant", "content": "", **message}, "done": done, **extra}


def reply(*texts: str, tool_calls: list[tuple[str, object]] = (), done_reason: str = "stop") -> bytes:
    """A streamed reply: text pieces, then tool calls (name, arguments), then the final chunk."""
    chunks = [chunk({"content": t}) for t in texts]
    if tool_calls:
        chunks.append(chunk({"tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in tool_calls]}))
    chunks.append(chunk({}, done=True, done_reason=done_reason, eval_count=20))
    return "".join(json.dumps(c) + "\n" for c in chunks).encode()


class FakeOllama:
    """Returns the scripted responses in order and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/api/chat"
        self.requests.append(json.loads(request.content))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        status, body = response
        return httpx.Response(status, content=body)


def make_client(fake: FakeOllama, tmp_path, **overrides) -> TestClient:
    settings = Settings(database_file=tmp_path / "bookings.sqlite3", admin_token="secret", **overrides)
    ollama = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(fake.handler))
    return TestClient(create_app(settings, client=ollama))


def chat(client: TestClient, msg: str) -> list[dict]:
    res = client.post("/api/chat", json={"session_id": SESSION, "message": msg})
    assert res.status_code == 200, res.text
    assert res.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in res.text.splitlines() if line.startswith("data: ")]


def test_tool_loop_end_to_end(tmp_path, frozen_clock):
    fake = FakeOllama(
        (200, reply(tool_calls=[("check_availability", {"date": FRI.isoformat(), "party_size": 4})])),
        (200, reply("We have ", "7:00 pm open.")),
    )
    client = make_client(fake, tmp_path)
    events = chat(client, "Table for 4 this Friday?")

    assert [e["type"] for e in events] == ["round", "status", "round", "text", "text", "done"]
    assert events[1]["text"] == "Checking availability…"
    assert "".join(e["text"] for e in events if e["type"] == "text") == "We have 7:00 pm open."

    first, second = fake.requests
    # Request shape: model, streaming, options, function tools, system message with today's date.
    assert first["model"] == MODEL and first["stream"] is True
    assert first["options"] == {"temperature": 0.2, "num_predict": 800, "num_ctx": 8192}
    assert [t["function"]["name"] for t in first["tools"]] == [
        "check_availability", "create_reservation", "save_catering_request"]
    assert all(t["type"] == "function" for t in first["tools"])
    system = first["messages"][0]
    assert system["role"] == "system" and "Today is Tuesday, December 08, 2026" in system["content"]
    assert first["messages"][1] == {"role": "user", "content": "Table for 4 this Friday?"}

    # The tool result goes back as a "tool" message, and history is append-only.
    assert second["messages"][1:3] == first["messages"][1:2] + [second["messages"][2]]
    assert second["messages"][2]["role"] == "assistant"
    assert second["messages"][2]["tool_calls"][0]["function"]["name"] == "check_availability"
    result = second["messages"][3]
    assert result["role"] == "tool" and result["tool_name"] == "check_availability"
    assert "17:00" in json.loads(result["content"])["available_times"]


def test_bad_tool_input_is_returned_as_an_error_and_not_run(tmp_path, frozen_clock):
    fake = FakeOllama(
        (200, reply(tool_calls=[("create_reservation", {"name": "Ana", "phone": "512-555-0100",
                                                         "date": FRI.isoformat(), "time": "7pm", "party_size": 2})])),
        (200, reply("Which time works: 19:00 or 19:30?")),
    )
    client = make_client(fake, tmp_path)
    chat(client, "Book Friday 7pm for 2, Ana, 512-555-0100")
    result = fake.requests[1]["messages"][3]
    assert result["role"] == "tool" and "INVALID_INPUT" in json.loads(result["content"])
    assert client.app.state.reservations.store.list_reservations() == []


def test_arguments_sent_as_a_json_string_still_work(tmp_path, frozen_clock):
    args = json.dumps({"date": FRI.isoformat(), "party_size": 2})
    fake = FakeOllama(
        (200, reply(tool_calls=[("check_availability", args)])),
        (200, reply("Friday has tables from 5 pm.")),
    )
    client = make_client(fake, tmp_path)
    chat(client, "Friday for 2?")
    result = json.loads(fake.requests[1]["messages"][3]["content"])
    assert "available_times" in result


def test_booking_through_chat_writes_the_reservation(tmp_path, frozen_clock):
    fake = FakeOllama(
        (200, reply(tool_calls=[("create_reservation", {"name": "Ana", "phone": "512-555-0100",
                                                         "date": FRI.isoformat(), "time": "19:00", "party_size": 2})])),
        (200, reply("Booked!")),
    )
    client = make_client(fake, tmp_path)
    chat(client, "Yes, confirm it")
    rows = client.app.state.reservations.store.list_reservations()
    assert len(rows) == 1 and rows[0]["slot"] == time(19, 0).strftime("%H:%M")
    admin = client.get("/admin", params={"token": "secret"})
    assert admin.status_code == 200 and "Ana" in admin.text


def test_tool_call_cut_off_by_the_length_limit_is_never_run(tmp_path, frozen_clock):
    fake = FakeOllama(
        (200, reply(tool_calls=[("create_reservation", {"name": "Ana", "phone": "512-555-0100",
                                                         "date": FRI.isoformat(), "time": "19:00", "party_size": 2})],
                    done_reason="length")),
    )
    client = make_client(fake, tmp_path)
    events = chat(client, "Confirm")
    assert events[-1]["type"] == "error"
    assert client.app.state.reservations.store.list_reservations() == []


def test_model_server_error_gives_a_friendly_message_and_forgets_the_turn(tmp_path, frozen_clock):
    fake = FakeOllama(
        (404, json.dumps({"error": "model 'llama3.1:8b' not found"}).encode()),
        (200, reply("Hi! How can I help?")),
    )
    client = make_client(fake, tmp_path)
    events = chat(client, "Hola")
    assert [e["type"] for e in events] == ["round", "error"] and "llámanos" in events[-1]["text"]
    chat(client, "Hi")
    # The failed turn is not in the history sent next time.
    assert fake.requests[1]["messages"][1:] == [{"role": "user", "content": "Hi"}]


def test_error_in_the_middle_of_the_stream(tmp_path, frozen_clock):
    body = (json.dumps(chunk({"content": "Let me"})) + "\n" + json.dumps({"error": "out of memory"}) + "\n").encode()
    client = make_client(FakeOllama((200, body)), tmp_path)
    events = chat(client, "Do you have parking?")
    assert events[-1]["type"] == "error" and "call us" in events[-1]["text"]


def test_ollama_not_running(tmp_path, frozen_clock):
    client = make_client(FakeOllama(httpx.ConnectError("Connection refused")), tmp_path)
    events = chat(client, "Do you have parking?")
    assert [e["type"] for e in events] == ["round", "error"]


def test_empty_reply_is_treated_as_an_error(tmp_path, frozen_clock):
    client = make_client(FakeOllama((200, reply())), tmp_path)
    events = chat(client, "Hello")
    assert events[-1]["type"] == "error"


def test_endless_tool_calls_stop_after_a_few_rounds(tmp_path, frozen_clock):
    call = reply(tool_calls=[("check_availability", {"date": FRI.isoformat(), "party_size": 2})])
    fake = FakeOllama(*[(200, call)] * 6)
    client = make_client(fake, tmp_path)
    events = chat(client, "Friday?")
    assert events[-1]["type"] == "error" and len(fake.requests) == 6


@pytest.mark.parametrize(
    "payload, status",
    [
        ({"session_id": SESSION, "message": "x" * 801}, 413),
        ({"session_id": "bad id!", "message": "hi"}, 422),
        ({"session_id": SESSION, "message": ""}, 422),
    ],
)
def test_input_limits(tmp_path, frozen_clock, payload, status):
    client = make_client(FakeOllama(), tmp_path)
    assert client.post("/api/chat", json=payload).status_code == status


def test_rate_limit(tmp_path, frozen_clock):
    fake = FakeOllama(*[(200, reply("ok"))] * 2)
    client = make_client(fake, tmp_path, rate_limit_per_minute=2)
    chat(client, "one")
    chat(client, "two")
    assert client.post("/api/chat", json={"session_id": SESSION, "message": "three"}).status_code == 429


def test_pages(tmp_path, frozen_clock):
    client = make_client(FakeOllama(), tmp_path)
    assert "Casa Ámbar" in client.get("/").text
    assert client.get("/static/widget.js").status_code == 200
    assert client.get("/api/info").json()["short_name"] == "Casa Ámbar"
    assert client.get("/healthz").json() == {"ok": True, "model": MODEL}
    assert client.get("/admin").status_code == 404
    assert client.get("/admin", params={"token": "wrong"}).status_code == 404
    assert (ROOT / "static" / "widget.css").exists()


def test_unexpected_error_still_ends_the_stream(tmp_path, frozen_clock):
    def boom(*_args, **_kwargs):
        raise TypeError("something unexpected")

    broken = SimpleNamespace(stream=boom)
    settings = Settings(database_file=tmp_path / "bookings.sqlite3")
    client = TestClient(create_app(settings, client=broken))
    events = chat(client, "Hello")
    assert [e["type"] for e in events] == ["round", "error"]
