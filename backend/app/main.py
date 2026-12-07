"""FastAPI entrypoint for the Fravi backend."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    ALBUMS_DIR,
    CORS_ORIGIN_REGEX,
    CORS_ORIGINS,
    FRAMES_DIR,
    JOBS_DIR,
    PROJECT_ROOT,
    RETENTION_HOURS,
    UPLOADS_DIR,
    ensure_storage_dirs,
)
from app.routes.albums import router as albums_router
from app.routes.demo import router as demo_router
from app.routes.extract import recover_unfinished_jobs_on_startup
from app.routes.extract import router as extract_router
from app.routes.health import router as health_router
from app.routes.privacy import router as privacy_router
from app.routes.upload import router as upload_router
from services.privacy import purge_expired_data


async def _periodic_retention_sweep() -> None:
    while True:
        try:
            await asyncio.sleep(3600)
            purge_expired_data(
                uploads_dir=UPLOADS_DIR,
                jobs_dir=JOBS_DIR,
                frames_dir=FRAMES_DIR,
                albums_dir=ALBUMS_DIR,
                retention_hours=RETENTION_HOURS,
            )
        except asyncio.CancelledError:
            break
        except Exception:
            logging.getLogger("fravi.retention").exception("Periodic retention sweep failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ensure local storage directories exist, sweep expired files on boot, and schedule 24h cleanup."""
    if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1":
        cv2.setNumThreads(1)
    ensure_storage_dirs()
    purge_expired_data(
        uploads_dir=UPLOADS_DIR,
        jobs_dir=JOBS_DIR,
        frames_dir=FRAMES_DIR,
        albums_dir=ALBUMS_DIR,
        retention_hours=RETENTION_HOURS,
    )
    recover_unfinished_jobs_on_startup(auto_resume=True)
    sweep_task = asyncio.create_task(_periodic_retention_sweep())
    try:
        yield
    finally:
        sweep_task.cancel()
        try:
            await sweep_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Fravi API",
    description="Video upload and angle-discovery backend powered by FastAPI and FFmpeg.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(upload_router)
app.include_router(extract_router)
app.include_router(albums_router)
app.include_router(privacy_router)
app.include_router(demo_router)

_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    _assets_dir = _FRONTEND_DIST / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api" or full_path == "health":
            raise HTTPException(status_code=404, detail="Not found")
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_FRONTEND_DIST / "index.html")
