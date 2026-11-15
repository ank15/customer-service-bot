"""ASGI entry point: `.venv/bin/uvicorn app.main:app`. Kept separate from
app.server so importing the server (e.g. in tests) has no side effects."""

from app.server import create_app

app = create_app()
