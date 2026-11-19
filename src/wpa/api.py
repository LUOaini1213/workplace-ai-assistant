"""HTTP service.

    uvicorn wpa.api:app --port 8000

The caller's identity comes from the ``X-User-Id`` header. That header stands in for the identity a real
deployment would take from single sign-on; it is not authentication. Every user-scoped route reads it, so
memory, pending actions and audit entries are only ever returned to their owner.
"""
from __future__ import annotations

import json
import re

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import config
from .app import Assistant

MONITOR = config.ROOT / "monitor"
USER_ID = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class ChatBody(BaseModel):
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)


def user_id(x_user_id: str = Header(...)) -> str:
    if not USER_ID.match(x_user_id):
        raise HTTPException(400, "X-User-Id must be a short lower-case id")
    return x_user_id


def create_app(assistant: Assistant | None = None) -> FastAPI:
    app = FastAPI(title="Workplace AI assistant", version="0.1.0")
    state: dict = {"assistant": assistant}

    def get() -> Assistant:
        if state["assistant"] is None:
            state["assistant"] = Assistant.from_config()
        return state["assistant"]

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/monitor"):
            response.headers.setdefault("Content-Security-Policy",
                                        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                        "script-src 'self' 'unsafe-inline'; img-src 'self' data:")
            response.headers.setdefault("Cache-Control", "no-store")
        else:
            response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        return response

    @app.get("/health")
    def health():
        a = get()
        return {"status": "ok", "model": a.llm.name, "chunks": len(a.index.chunks), "threads": len(a.index.threads)}

    @app.post("/v1/ask")
    def ask(body: AskBody, user: str = Depends(user_id)):
        return get().ask(body.question, user_id=user).public()

    @app.get("/v1/threads/{thread_id}/digest")
    def digest(thread_id: str, user: str = Depends(user_id)):
        try:
            return get().digest(thread_id).public()
        except KeyError:
            raise HTTPException(404, "unknown thread") from None

    @app.post("/v1/chat")
    def chat(body: ChatBody, user: str = Depends(user_id)):
        return get().chat(user, body.session_id, body.message).public()

    def decide(action_id: str, user: str, approve: bool):
        try:
            return get().decide(user, action_id, approve).public()
        except PermissionError:
            raise HTTPException(403, "no pending action with that id for this user") from None

    @app.post("/v1/actions/{action_id}/confirm")
    def confirm(action_id: str, user: str = Depends(user_id)):
        return decide(action_id, user, True)

    @app.post("/v1/actions/{action_id}/reject")
    def reject(action_id: str, user: str = Depends(user_id)):
        return decide(action_id, user, False)

    @app.get("/v1/actions")
    def pending(user: str = Depends(user_id)):
        return [a.public() for a in get().gate.pending(user)]

    @app.get("/v1/memory")
    def memory(user: str = Depends(user_id)):
        return [i.public() for i in get().long.items(user)]

    @app.delete("/v1/memory/{item_id}")
    def forget_one(item_id: str, user: str = Depends(user_id)):
        if not get().long.delete(user, item_id):
            raise HTTPException(404, "no such note for this user")
        get().audit.append("memory_deleted", user, None, None, {"item": item_id})
        return {"deleted": 1}

    @app.delete("/v1/memory")
    def forget_all(user: str = Depends(user_id)):
        n = get().long.delete_all(user)
        get().audit.append("memory_deleted_all", user, None, None, {"count": n})
        return {"deleted": n}

    @app.get("/v1/audit")
    def audit(user: str = Depends(user_id)):
        return get().audit.entries(user)

    @app.get("/v1/audit/verify")
    def audit_verify():
        bad = get().audit.verify()
        return {"intact": bad is None, "first_bad_entry": bad}

    @app.get("/metrics/summary")
    def metrics():
        out = {"live": get().metrics.summary()}
        evaluated = config.RESULTS / "summary.json"
        if evaluated.exists():
            out["evaluation"] = json.loads(evaluated.read_text(encoding="utf-8"))
        return out

    @app.get("/monitor/")
    def monitor_page():
        return FileResponse(MONITOR / "index.html", media_type="text/html")

    @app.get("/monitor/data.json")
    def monitor_data():
        path = MONITOR / "data.json"
        if not path.exists():
            return JSONResponse({"models": []})
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/monitor/data.js")
    def monitor_script():
        path = MONITOR / "data.js"
        if not path.exists():
            return Response("window.MONITOR_DATA = null;\n", media_type="text/javascript")
        return FileResponse(path, media_type="text/javascript")

    return app


app = create_app()
