from __future__ import annotations

import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from config import settings
from db.database import get_sync_db
from modules.downloader import VIDEO_EXTENSIONS


def _is_inside_raw_videos(path: Path) -> bool:
    try:
        resolved = path.resolve()
        raw_root = settings.raw_videos_dir.resolve()
        return raw_root in resolved.parents
    except Exception:
        return False


def _is_brand_asset_path(path: Path) -> bool:
    try:
        rel = path.resolve().relative_to(settings.raw_videos_dir.resolve())
        return bool(rel.parts) and rel.parts[0].startswith("brand_camp_")
    except Exception:
        return False


def get_storage_stats() -> dict[str, Any]:
    """Return disk usage stats for raw downloads, pre-burn clean caches, rendered clips, and transcripts."""
    raw_bytes = 0
    raw_files = 0
    if settings.raw_videos_dir.exists():
        for p in settings.raw_videos_dir.rglob("*"):
            if p.is_file() and not _is_brand_asset_path(p):
                try:
                    raw_bytes += p.stat().st_size
                    if p.suffix.lower() in VIDEO_EXTENSIONS or p.suffix.lower() in (".part", ".ytdl", ".temp"):
                        raw_files += 1
                except Exception:
                    pass

    clean_cache_bytes = 0
    clean_cache_files = 0
    rendered_bytes = 0
    rendered_files = 0
    if settings.rendered_clips_dir.exists():
        for p in settings.rendered_clips_dir.iterdir():
            if not p.is_file():
                continue
            try:
                sz = p.stat().st_size
                if p.name.endswith("_clean.mp4"):
                    clean_cache_bytes += sz
                    clean_cache_files += 1
                elif p.suffix.lower() == ".mp4":
                    rendered_bytes += sz
                    rendered_files += 1
            except Exception:
                pass

    return {
        "raw_files": raw_files,
        "raw_mb": round(raw_bytes / 1048576.0, 1),
        "clean_cache_files": clean_cache_files,
        "clean_cache_mb": round(clean_cache_bytes / 1048576.0, 1),
        "rendered_files": rendered_files,
        "rendered_mb": round(rendered_bytes / 1048576.0, 1),
        "auto_clean_days": int(settings.auto_clean_source_after_days),
        "auto_clean_when_rendered": bool(settings.auto_clean_source_when_rendered),
    }


def clean_raw_downloads(
    *,
    mode: str = "auto",
    max_age_days: int | None = None,
) -> dict[str, Any]:
    """
    Safely clean raw downloaded source videos in `storage/raw_videos/` and stale `clip_*_clean.mp4` caches
    while ALWAYS preserving transcripts, brand logos/photos, and final rendered clips!

    Modes:
      - `auto`: deletes raw videos that have 0 active/pending/planned/rendering clips AND are either
        older than `AUTO_CLEAN_SOURCE_AFTER_DAYS` OR all planned clips are finished when
        `AUTO_CLEAN_SOURCE_WHEN_RENDERED=True`.
      - `manual`: deletes ALL raw videos in `storage/raw_videos/` that are NOT currently needed by any
        active source (`pending`/`downloading`/`transcribing`) or unrendered clip (`planned`/`rendering`).
    """
    days = settings.auto_clean_source_after_days if max_age_days is None else max_age_days
    age_cutoff = time.time() - max(0, int(days)) * 86400
    clean_on_done = bool(settings.auto_clean_source_when_rendered)

    conn = get_sync_db()
    bytes_freed = 0
    files_deleted = 0
    clean_caches_deleted = 0
    sources_cleaned = 0

    try:
        # 1. Identify which raw video paths are STILL actively needed (must NOT be deleted!)
        protected_paths: set[Path] = set()
        active_rows = conn.execute(
            """
            SELECT DISTINCT sv.local_path
            FROM source_videos sv
            WHERE sv.local_path != ''
              AND (
                sv.status IN ('pending', 'downloading', 'transcribing')
                OR EXISTS (
                    SELECT 1 FROM clips cl
                    WHERE cl.source_video_id = sv.id
                      AND cl.status IN ('planned', 'rendering')
                )
              )
            """
        ).fetchall()
        for r in active_rows:
            try:
                p = Path(str(r[0])).resolve()
                protected_paths.add(p)
            except Exception:
                pass

        # 2. Evaluate completed source_videos eligible for cleanup
        cand_rows = conn.execute(
            """
            SELECT sv.id, sv.local_path, sv.status,
                   (SELECT COUNT(*) FROM clips cl WHERE cl.source_video_id = sv.id AND cl.status IN ('planned', 'rendering')) AS unrendered_cnt,
                   (SELECT COUNT(*) FROM clips cl WHERE cl.source_video_id = sv.id AND cl.status NOT IN ('rejected')) AS total_clips
            FROM source_videos sv
            WHERE sv.local_path != ''
            """
        ).fetchall()

        cleaned_paths: set[Path] = set()
        for row in cand_rows:
            sv_id = int(row["id"])
            lp_str = str(row["local_path"] or "")
            if not lp_str:
                continue
            lp = Path(lp_str)
            if not _is_inside_raw_videos(lp) or _is_brand_asset_path(lp):
                # Never delete user's external local video files or campaign brand logos!
                continue
            if int(row["unrendered_cnt"]) > 0 or str(row["status"]) in ("pending", "downloading", "transcribing"):
                continue

            resolved_lp = lp.resolve()
            if resolved_lp in protected_paths:
                continue

            if not lp.exists():
                conn.execute(
                    "UPDATE source_videos SET local_path = '', status = CASE WHEN status = 'planned' THEN 'cleaned' ELSE status END WHERE id = ?",
                    (sv_id,),
                )
                continue

            should_delete = False
            if mode == "manual":
                should_delete = True
            else:
                mtime = lp.stat().st_mtime
                if int(days) > 0 and mtime <= age_cutoff:
                    should_delete = True
                elif clean_on_done and int(row["total_clips"]) > 0 and str(row["status"]) == "planned":
                    should_delete = True

            if should_delete:
                if resolved_lp not in cleaned_paths:
                    try:
                        sz = lp.stat().st_size
                        lp.unlink(missing_ok=True)
                        bytes_freed += sz
                        files_deleted += 1
                        cleaned_paths.add(resolved_lp)
                        # Remove empty parent folder (only if it has no logos/photos/other files)
                        parent = lp.parent
                        if parent != settings.raw_videos_dir and parent.is_dir():
                            remaining = [x for x in parent.iterdir()]
                            if not remaining:
                                shutil.rmtree(parent, ignore_errors=True)
                    except Exception:
                        continue
                conn.execute(
                    "UPDATE source_videos SET local_path = '', status = 'cleaned' WHERE id = ?",
                    (sv_id,),
                )
                sources_cleaned += 1

        # 3. In manual mode (or old orphans in auto mode), also sweep orphan video/.part files inside storage/raw_videos/
        if settings.raw_videos_dir.exists():
            for p in list(settings.raw_videos_dir.rglob("*")):
                if not p.is_file() or _is_brand_asset_path(p):
                    continue
                if p.suffix.lower() not in VIDEO_EXTENSIONS and p.suffix.lower() not in (".part", ".ytdl", ".temp"):
                    continue
                rp = p.resolve()
                if rp in protected_paths or rp in cleaned_paths:
                    continue
                try:
                    if mode == "manual" or (int(days) > 0 and p.stat().st_mtime <= age_cutoff):
                        sz = p.stat().st_size
                        p.unlink(missing_ok=True)
                        bytes_freed += sz
                        files_deleted += 1
                        cleaned_paths.add(rp)
                except Exception:
                    pass
            # Clean empty subdirectories inside raw_videos/
            for d in sorted(settings.raw_videos_dir.rglob("*"), key=lambda x: len(x.parts), reverse=True):
                if d.is_dir() and not _is_brand_asset_path(d):
                    try:
                        if not any(d.iterdir()):
                            d.rmdir()
                    except Exception:
                        pass

        # 4. Clean pre-burn `clip_{id}_clean.mp4` caches for clips already approved/uploaded/submitted/rejected (or orphan)
        active_review_ids = {
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM clips WHERE status IN ('ready_for_review', 'saved', 'planned', 'rendering')"
            ).fetchall()
        }
        if settings.rendered_clips_dir.exists():
            for cp in settings.rendered_clips_dir.glob("clip_*_clean.mp4"):
                try:
                    stem = cp.stem  # clip_<id>_clean
                    cid_str = stem.replace("clip_", "").replace("_clean", "")
                    cid = int(cid_str) if cid_str.isdigit() else -1
                except Exception:
                    cid = -1
                if cid not in active_review_ids:
                    try:
                        sz = cp.stat().st_size
                        cp.unlink(missing_ok=True)
                        bytes_freed += sz
                        clean_caches_deleted += 1
                        if cid > 0:
                            conn.execute("UPDATE clips SET clean_path = '' WHERE id = ?", (cid,))
                    except Exception:
                        pass

        conn.commit()
    finally:
        conn.close()

    return {
        "files_deleted": files_deleted,
        "clean_caches_deleted": clean_caches_deleted,
        "sources_cleaned": sources_cleaned,
        "bytes_freed": bytes_freed,
        "mb_freed": round(bytes_freed / 1048576.0, 1),
    }
