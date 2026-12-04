"""Background worker pool + optional Celery/Redis queue adapter with SSE streaming & cancel/retry."""

from __future__ import annotations

import importlib.util
import os
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable


class JobCancelledError(RuntimeError):
    """Raised cleanly inside worker stages when a job is cancelled by the user."""


class JobQueueManager:
    """Manages queued background extraction jobs, cancel tokens, retries, and SSE subscribers."""

    def __init__(self, max_workers: int | None = None) -> None:
        workers = max_workers or max(1, int(os.environ.get("FRAVI_QUEUE_WORKERS", "2")))
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fravi-job")
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._subscribers: dict[str, list[queue.Queue[dict[str, Any]]]] = {}
        self._recent_events: dict[str, list[dict[str, Any]]] = {}

    @property
    def backend_name(self) -> str:
        requested = os.environ.get("FRAVI_QUEUE_BACKEND", "auto").lower()
        has_celery = importlib.util.find_spec("celery") is not None
        if requested == "celery" and has_celery:
            return "celery_redis"
        return "worker_pool"

    def get_cancel_event(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[job_id] = ev
            return ev

    def reset_for_run(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = threading.Event()
            self._cancel_events[job_id] = ev
            self._recent_events[job_id] = []
            return ev

    def request_cancel(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[job_id] = ev
            ev.set()
            fut = self._futures.get(job_id)
            if fut is not None:
                fut.cancel()
            return True

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            return bool(ev and ev.is_set())

    def enqueue(
        self,
        job_id: str,
        worker_fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> str:
        """Queue a job cleanly in Celery (if enabled & installed) or the worker pool."""
        self.reset_for_run(job_id)

        if self.backend_name == "celery_redis":
            try:
                from backend.app.celery_app import dispatch_extraction_task  # type: ignore

                if dispatch_extraction_task(job_id=job_id, *args, **kwargs):
                    return "celery_redis"
            except Exception:
                pass

        fut = self._executor.submit(worker_fn, *args, **kwargs)
        with self._lock:
            self._futures[job_id] = fut
        return "worker_pool"

    def publish_event(self, job_id: str, event_type: str, data: dict[str, Any]) -> None:
        event_obj = {"event": event_type, "data": data}
        with self._lock:
            history = self._recent_events.setdefault(job_id, [])
            history.append(event_obj)
            if len(history) > 120:
                del history[: len(history) - 120]
            subs = list(self._subscribers.get(job_id, []))

        for sub_q in subs:
            try:
                sub_q.put_nowait(event_obj)
            except queue.Full:
                pass

    def subscribe(self, job_id: str, replay_batches: bool = True) -> queue.Queue[dict[str, Any]]:
        sub_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with self._lock:
            if replay_batches:
                for ev in self._recent_events.get(job_id, []):
                    if ev["event"] == "batch":
                        try:
                            sub_q.put_nowait(ev)
                        except queue.Full:
                            break
            self._subscribers.setdefault(job_id, []).append(sub_q)
        return sub_q

    def unsubscribe(self, job_id: str, sub_q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            try:
                subs.remove(sub_q)
            except ValueError:
                pass


JOB_QUEUE = JobQueueManager()
