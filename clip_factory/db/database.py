from __future__ import annotations

import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import aiosqlite

from config import settings


SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


async def init_db() -> None:
    """Initialize SQLite database and seed default 5 V1 channels if empty."""
    settings.ensure_directories()
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    async with aiosqlite.connect(settings.db_path) as db:
        await db.executescript(schema_sql)
        # Safe additive migrations for existing DBs
        cursor = await db.execute("PRAGMA table_info(campaigns)")
        existing_cols = {row[1] for row in await cursor.fetchall()}
        if "allowed_platforms" not in existing_cols:
            await db.execute("ALTER TABLE campaigns ADD COLUMN allowed_platforms TEXT NOT NULL DEFAULT '[]'")
        if "platform_payouts_json" not in existing_cols:
            await db.execute("ALTER TABLE campaigns ADD COLUMN platform_payouts_json TEXT NOT NULL DEFAULT '{}'")
        ch_cursor = await db.execute("PRAGMA table_info(channels)")
        ch_cols = {row[1] for row in await ch_cursor.fetchall()}
        if "platform" not in ch_cols:
            await db.execute("ALTER TABLE channels ADD COLUMN platform TEXT NOT NULL DEFAULT 'youtube'")
        # Recover any in-flight jobs that were interrupted by an unexpected server restart
        await db.execute("UPDATE source_videos SET status = 'pending' WHERE status IN ('downloading', 'transcribing')")
        await db.execute("UPDATE clips SET status = 'planned' WHERE status = 'rendering'")
        await db.execute("UPDATE clips SET status = 'approved' WHERE status = 'uploading'")
        await db.commit()

        cursor = await db.execute("SELECT COUNT(*) FROM channels")
        row = await cursor.fetchone()
        if row and row[0] == 0:
            for idx in range(1, 6):
                slot = f"ch_{idx:02d}"
                profile_dir = settings.profiles_dir / slot
                profile_dir.mkdir(parents=True, exist_ok=True)
                await db.execute(
                    """
                    INSERT INTO channels (slot_code, name, niche, profile_dir, daily_limit, is_active)
                    VALUES (?, ?, ?, ?, ?, 1)
                    """,
                    (
                        slot,
                        f"Shorts Channel {idx:02d}",
                        "General / Podcasts",
                        str(profile_dir),
                        settings.max_shorts_per_channel_per_day,
                    ),
                )
            await db.commit()


@asynccontextmanager
async def get_db() -> AsyncIterator[aiosqlite.Connection]:
    db = await aiosqlite.connect(settings.db_path)
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
    finally:
        await db.close()


def get_sync_db() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


async def log_job(
    worker_name: str,
    job_type: str,
    message: str,
    *,
    ref_id: int | None = None,
    level: str = "INFO",
) -> None:
    async with get_db() as db:
        await db.execute(
            """
            INSERT INTO job_logs (worker_name, job_type, ref_id, level, message)
            VALUES (?, ?, ?, ?, ?)
            """,
            (worker_name, job_type, ref_id, level, message),
        )
        await db.commit()


async def get_channel_uploads_today(db: aiosqlite.Connection, channel_id: int) -> int:
    cursor = await db.execute(
        """
        SELECT COUNT(*) FROM clips
        WHERE channel_id = ?
          AND uploaded_at IS NOT NULL
          AND date(uploaded_at) = date('now')
        """,
        (channel_id,),
    )
    row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def fetch_all_dicts(
    db: aiosqlite.Connection, query: str, params: tuple[Any, ...] = ()
) -> list[dict[str, Any]]:
    cursor = await db.execute(query, params)
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def fetch_one_dict(
    db: aiosqlite.Connection, query: str, params: tuple[Any, ...] = ()
) -> dict[str, Any] | None:
    cursor = await db.execute(query, params)
    row = await cursor.fetchone()
    return dict(row) if row else None


def safe_json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default
