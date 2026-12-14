"""SQLite cache for detected segments, so we fetch and analyse each video only once."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# Next to this file, independent of the folder uvicorn is started from.
DEFAULT_DB_PATH = Path(__file__).parent / "cache.sqlite3"


def open_connection(db_path):
    # Looked up at call time (not as a default argument), so tests can
    # point DEFAULT_DB_PATH to a temporary file.
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    connection = sqlite3.connect(db_path)
    # (video_id, method) as key: the same video can have results from several
    # detectors (keyword-v1, later llm-v1) side by side.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS segments (
            video_id TEXT NOT NULL,
            method TEXT NOT NULL,
            segments_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (video_id, method)
        )
        """
    )
    return connection


def get_cached_segments(video_id, method, db_path=None):
    """Return the cached segment list, or None if this video/method was never cached."""
    connection = open_connection(db_path)
    try:
        # "?" placeholders let sqlite insert the values safely (no SQL injection).
        row = connection.execute(
            "SELECT segments_json FROM segments WHERE video_id = ? AND method = ?",
            (video_id, method),
        ).fetchone()
    finally:
        connection.close()

    if row is None:
        return None
    return json.loads(row[0])


def save_segments(video_id, method, segments, db_path=None):
    created_at = datetime.now(timezone.utc).isoformat()
    connection = open_connection(db_path)
    try:
        # "with connection" commits the transaction when the block succeeds.
        with connection:
            connection.execute(
                "INSERT OR REPLACE INTO segments (video_id, method, segments_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (video_id, method, json.dumps(segments), created_at),
            )
    finally:
        connection.close()
