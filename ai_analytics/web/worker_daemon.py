"""Periodic background sync worker for live OpenRouter & Epoch AI updates."""

from __future__ import annotations

import logging
import threading

from ai_analytics.core.config import Settings
from ai_analytics.ingest.pipeline import run_full_sync

logger = logging.getLogger("ai_analytics.worker")


class BackgroundSyncWorker:
    """Runs initial startup catch-up if DB is empty, then refreshes on interval."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.last_status: str = "idle"
        self.last_error: str = ""

    def trigger_once(self) -> dict[str, object] | None:
        if not self._lock.acquire(blocking=False):
            return None
        try:
            self.last_status = "syncing"
            summary = run_full_sync(self.settings, include_rss=False)
            self.last_status = "ok"
            self.last_error = ""
            logger.info("Background sync completed: %s", summary)
            return summary
        except Exception as exc:
            self.last_status = "error"
            self.last_error = str(exc)
            logger.warning("Background sync failed: %s", exc)
            return None
        finally:
            self._lock.release()

    def _loop(self) -> None:
        interval = max(300, self.settings.sync_interval_minutes * 60)
        while not self._stop_event.wait(interval):
            self.trigger_once()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="ai-analytics-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
