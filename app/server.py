"""Web server: a thin HTTP layer over the agent.

    .venv/bin/uvicorn app.main:app --reload          # then open http://localhost:8000

Endpoints (JSON):
    GET  /api/health                      provider + model in use
    GET  /api/customers                   the "Log in as" list (simulated login)
    POST /api/sessions   {customer_id}    start a chat -> session_id
    POST /api/chat       {session_id, message}
    POST /api/approvals  {session_id, action_id, approve}   <- the ONLY way to approve
    GET  /api/sessions/{id}/trace         every event of the conversation (debug panel)
    POST /api/reset                       re-seed the mock store

The server holds no business logic. Policy lives in app.policy and approval in
app.approvals; the server only routes requests. Keeping the HTTP layer thin means
the same agent runs from the CLI, the web, evals, and (Phase 3) an MCP server.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import db
from app.agent.harness import Agent, Session
from app.approvals import ApprovalError

STATIC = Path(__file__).parent / "static"


class NewSession(BaseModel):
    customer_id: str = Field(pattern=r"^C\d{3}$")


class ChatIn(BaseModel):
    session_id: str
    # Input limit = cheap guardrail: caps tokens per turn and blocks huge paste attacks.
    message: str = Field(min_length=1, max_length=2000)


class ApprovalIn(BaseModel):
    session_id: str
    action_id: str
    approve: bool


def create_app(conn: sqlite3.Connection | None = None, agent: Agent | None = None) -> FastAPI:
    """App factory: tests pass a temp DB and an agent with a fake LLM."""
    if conn is None:
        conn = db.connect()
        db.init_db(conn)                 # demo: fresh mock store on every start
    agent = agent or Agent(conn)
    sessions: dict[str, Session] = {}
    # One SQLite connection + in-memory sessions -> serialize requests. Fine for a
    # demo; production would use a DB pool and a session store (Phase 4/5).
    lock = threading.Lock()

    app = FastAPI(title="ShopAssist")

    def get_session(session_id: str) -> Session:
        s = sessions.get(session_id)
        if s is None:
            raise HTTPException(404, "Unknown session. Start a new chat.")
        return s

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "provider": agent.provider.name, "model": agent.model}

    @app.get("/api/customers")
    def customers() -> list[dict]:
        return [dict(r) for r in conn.execute("SELECT id, name FROM customers ORDER BY id")]

    @app.post("/api/sessions")
    def new_session(body: NewSession) -> dict:
        with lock:
            try:
                s = agent.new_session(body.customer_id)
            except ValueError as e:
                raise HTTPException(404, str(e)) from e
            sessions[s.id] = s
            name = conn.execute("SELECT name FROM customers WHERE id = ?",
                                (s.customer_id,)).fetchone()["name"]
        return {"session_id": s.id, "customer_id": s.customer_id, "customer_name": name}

    # Sync (def, not async def) endpoints: FastAPI runs them in a thread pool, so a
    # slow LLM call doesn't freeze the server for other requests.
    @app.post("/api/chat")
    def chat(body: ChatIn) -> dict:
        with lock:
            s = get_session(body.session_id)
            return agent.run_turn(s, body.message).to_dict()

    @app.post("/api/approvals")
    def approve(body: ApprovalIn) -> dict:
        with lock:
            s = get_session(body.session_id)
            try:
                return agent.handle_approval(s, body.action_id, body.approve).to_dict()
            except ApprovalError as e:
                raise HTTPException(409, str(e)) from e

    @app.get("/api/sessions/{session_id}/trace")
    def trace(session_id: str) -> list[dict]:
        get_session(session_id)
        return [{"turn": r["turn"], "kind": r["kind"], "payload": json.loads(r["payload"]),
                 "created_at": r["created_at"]} for r in db.get_traces(conn, session_id)]

    @app.post("/api/reset")
    def reset() -> dict:
        with lock:
            db.init_db(conn)
            sessions.clear()
        return {"status": "reset"}

    return app

