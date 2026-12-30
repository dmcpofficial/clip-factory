from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from config import settings
from db.database import init_db
from web.routes import router as web_router
from workers.render_worker import render_worker
from workers.upload_worker import upload_worker


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    render_task = asyncio.create_task(render_worker.run_forever(), name="render_worker")
    upload_task = asyncio.create_task(upload_worker.run_forever(), name="upload_worker")
    try:
        yield
    finally:
        render_worker.stop()
        upload_worker.stop()
        render_task.cancel()
        upload_task.cancel()
        await asyncio.gather(render_task, upload_task, return_exceptions=True)


app = FastAPI(
    title="Clip Factory — Automated Clipping & Content Rewards Pipeline",
    version="2.0.0",
    lifespan=lifespan,
)
_STATIC_DIR = Path(__file__).resolve().parent / "web" / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
app.include_router(web_router)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )
