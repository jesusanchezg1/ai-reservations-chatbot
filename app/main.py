"""FastAPI server: demo website, streaming chat endpoint and a small admin page."""
from __future__ import annotations

import html
import json
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import Assistant, ConversationStore
from .business import Business, Reservations, Store
from .config import ROOT, Settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC = ROOT / "static"


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    message: str = Field(min_length=1)


class RateLimiter:
    """Sliding one-minute window per client IP, so a public page cannot overload the model server."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True


def create_app(settings: Settings | None = None, client: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    business = Business.load(settings.business_file)
    store = Store(settings.database_file)
    reservations = Reservations(business, store)
    assistant = Assistant(settings, business, reservations, client=client)
    conversations = ConversationStore()
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await assistant.aclose()

    app = FastAPI(title=f"{business.data['short_name']} AI assistant", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.reservations = reservations
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    async def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz")
    async def health() -> dict:
        return {"ok": True, "model": settings.model}

    @app.get("/api/info")
    async def info() -> dict:
        d = business.data
        return {"name": d["name"], "short_name": d["short_name"], "phone": d["phone"], "notice": d["fictitious_notice"]}

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        message = body.message.strip()
        if not message or len(message) > settings.max_message_chars:
            raise HTTPException(413, f"Messages are limited to {settings.max_message_chars} characters.")
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.allow(client_ip):
            raise HTTPException(429, "Too many messages. Please wait a minute.")
        conv = conversations.get(body.session_id)
        if conv.user_turns >= settings.max_turns_per_session:
            raise HTTPException(429, "This chat is too long. Please start a new one.")
        if conv.lock.locked():
            raise HTTPException(409, "Please wait for the current reply to finish.")

        async def events():
            async with conv.lock:
                async for event in assistant.reply(conv, message):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/admin", response_class=HTMLResponse, include_in_schema=False)
    async def admin(token: str = "") -> HTMLResponse:
        if not settings.admin_token or token != settings.admin_token:
            raise HTTPException(404)

        def table(rows: list[dict], title: str) -> str:
            if not rows:
                return f"<h2>{title}</h2><p>None yet.</p>"
            head = "".join(f"<th>{html.escape(k)}</th>" for k in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values()) + "</tr>" for r in rows)
            return f"<h2>{title}</h2><table><tr>{head}</tr>{body}</table>"

        page = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Admin</title>"
            "<style>body{font:14px system-ui;margin:2rem}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px}</style>"
            "</head><body><h1>Reservations and catering requests</h1>"
            + table(store.list_reservations(), "Reservations")
            + table(store.list_catering(), "Catering requests")
            + "</body></html>"
        )
        return HTMLResponse(page)

    return app
