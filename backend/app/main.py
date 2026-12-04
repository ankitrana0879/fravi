"""FastAPI entrypoint for the Fravi backend."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import (
    ALBUMS_DIR,
    CORS_ORIGINS,
    CORS_ORIGIN_REGEX,
    FRAMES_DIR,
    JOBS_DIR,
    RETENTION_HOURS,
    UPLOADS_DIR,
    ensure_storage_dirs,
)
from app.routes.albums import router as albums_router
from app.routes.auth import router as auth_router
from app.routes.billing import router as billing_router
from app.routes.demo import router as demo_router
from app.routes.extract import router as extract_router
from app.routes.health import router as health_router
from app.routes.privacy import router as privacy_router
from app.routes.upload import router as upload_router
from services.billing import init_billing_db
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
            pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ensure local storage directories exist, sweep expired files on boot, and schedule 24h cleanup."""
    ensure_storage_dirs()
    init_billing_db()
    purge_expired_data(
        uploads_dir=UPLOADS_DIR,
        jobs_dir=JOBS_DIR,
        frames_dir=FRAMES_DIR,
        albums_dir=ALBUMS_DIR,
        retention_hours=RETENTION_HOURS,
    )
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
app.include_router(auth_router)
app.include_router(billing_router)
app.include_router(upload_router)
app.include_router(extract_router)
app.include_router(albums_router)
app.include_router(privacy_router)
app.include_router(demo_router)
