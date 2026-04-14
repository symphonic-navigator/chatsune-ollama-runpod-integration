"""FastAPI application factory and lifespan."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.auth import get_or_create_session_secret
from app.config import Settings
from app.database import Database

_THIS_DIR = Path(__file__).parent
TEMPLATES_DIR = _THIS_DIR / "templates"
STATIC_DIR = _THIS_DIR / "static"


def create_app(*, db: Database | None = None) -> FastAPI:
    settings = Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned_db = db is None
        if owned_db:
            app.state.db = Database(settings.db_path)
            await app.state.db.connect()
        else:
            app.state.db = db
        app.state.settings = settings
        app.state.session_secret = await get_or_create_session_secret(
            app.state.db
        )
        app.state.templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
        app.state.active_inferences = 0

        from app.watchdog import watchdog_loop
        watchdog_task = asyncio.create_task(
            watchdog_loop(db=app.state.db, settings=settings, app=app)
        )
        try:
            yield
        finally:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except (asyncio.CancelledError, Exception):
                pass
            if owned_db:
                await app.state.db.close()

    app = FastAPI(title="Chatsune CORI Gateway", lifespan=lifespan)

    from app.routers import setup as setup_router
    app.include_router(setup_router.router)

    from app.routers import api as api_router
    app.include_router(api_router.router)

    from app.routers import status as status_router
    app.include_router(status_router.router)

    from app.routers import admin as admin_router
    app.include_router(admin_router.router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/healthz")
    async def healthz():
        return JSONResponse({"status": "ok"})

    @app.get("/")
    async def root(request: Request):
        if not await request.app.state.db.has_any_user():
            return RedirectResponse("/setup", status_code=307)
        return RedirectResponse("/admin", status_code=307)

    return app
