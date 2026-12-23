"""Keeps a local copy of the database that the scheduled job publishes.

The hosted web app has no database server and no job of its own. It downloads this file instead.
"""

import logging
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from threading import Lock

import httpx

from crypto_news.store import SCHEMA_VERSION, SchemaMismatchError, schema_version

logger = logging.getLogger(__name__)


class SnapshotSync:
    def __init__(
        self,
        url: str,
        path: Path,
        refresh_seconds: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = url
        self._path = path
        self._refresh_seconds = refresh_seconds
        self._transport = transport
        self._lock = Lock()
        self._etag: str | None = None
        self._checked_at: float | None = None

    def refresh(self) -> None:
        """Download the snapshot if it is due and has changed.

        A failure is logged and the previous copy stays in use: old news beats an error page.
        """
        with self._lock:
            now = time.monotonic()
            if self._checked_at is not None and now - self._checked_at < self._refresh_seconds:
                return
            self._checked_at = now
            try:
                self._download()
            except (httpx.HTTPError, OSError, sqlite3.Error, SchemaMismatchError):
                logger.exception("Could not refresh the news snapshot")

    def _download(self) -> None:
        headers = {"If-None-Match": self._etag} if self._etag else {}
        with httpx.Client(timeout=30, follow_redirects=True, transport=self._transport) as client:
            response = client.get(self._url, headers=headers)
        if response.status_code == httpx.codes.NOT_MODIFIED:
            return
        response.raise_for_status()

        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=self._path.parent, suffix=".download")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(response.content)
            version = schema_version(Path(name))
            if version != SCHEMA_VERSION:
                raise SchemaMismatchError(f"The snapshot has schema version {version}")
            os.replace(name, self._path)
        finally:
            Path(name).unlink(missing_ok=True)
        self._etag = response.headers.get("etag")
        logger.info("Downloaded a news snapshot (%d KB)", len(response.content) // 1024)
