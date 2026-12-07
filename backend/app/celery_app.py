"""Optional Celery/Redis worker configuration for distributed queue execution."""

from __future__ import annotations

import importlib.util
import os
from typing import Any

BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")

celery_app: Any = None

if importlib.util.find_spec("celery") is not None:
    from celery import Celery  # pyright: ignore[reportMissingImports]

    celery_app = Celery("fravi", broker=BROKER_URL, backend=RESULT_BACKEND)
    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_acks_late=True,
        worker_prefetch_multiplier=1,
    )

    @celery_app.task(name="fravi.extract_and_analyze_job")
    def extract_and_analyze_task(job_id: str, options_dict: dict[str, Any]) -> str:
        from pathlib import Path

        from app.config import FRAMES_DIR, JOBS_DIR, UPLOADS_DIR
        from app.routes.extract import _run_extraction_worker
        from app.schemas import ExtractRequest, JobMetadata

        job_file = JOBS_DIR / f"{job_id}.json"
        import json

        job_meta = JobMetadata(**json.loads(job_file.read_text(encoding="utf-8")))
        video_path = UPLOADS_DIR / Path(job_meta.stored_filename).name
        options = ExtractRequest(**options_dict)
        _run_extraction_worker(
            job_id=job_id,
            job_file=job_file,
            video_path=video_path,
            output_dir=FRAMES_DIR / job_id,
            options=options,
        )
        return job_id


def dispatch_extraction_task(job_id: str, options_dict: dict[str, Any], **_: Any) -> bool:
    """Enqueue extraction on Celery/Redis if configured, returning False if unavailable."""
    if celery_app is None:
        return False
    celery_app.send_task("fravi.extract_and_analyze_job", args=[job_id, options_dict])
    return True
