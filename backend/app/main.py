"""Agent Studio backend: app setup. The routes live in `app/api/`, one module per area.

    uvicorn app.main:app --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Load keys before importing modules that read the environment at import time.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
load_dotenv(Path(__file__).resolve().parents[2] / "env")  # the repo-level key file

from . import migrations, storage, testing  # noqa: E402
from .api import ROUTERS  # noqa: E402
from .conversations import ConversationService  # noqa: E402
from .phone import PhoneService  # noqa: E402
from .runtime.runner import Runtime  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    storage.DATA.mkdir(parents=True, exist_ok=True)
    migrations.migrate_project_models()
    async with AsyncSqliteSaver.from_conn_string(str(storage.CHECKPOINTS)) as saver:
        app.state.runtime = Runtime(saver)
        app.state.convs = ConversationService(app.state.runtime)
        app.state.tests = testing.TestRunner(app.state.convs)
        app.state.phone = PhoneService(app.state.convs)
        await app.state.phone.start_if_enabled()
        try:
            yield
        finally:
            await app.state.phone.stop()


app = FastAPI(title="Agent Studio", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)
for router in ROUTERS:
    app.include_router(router)
