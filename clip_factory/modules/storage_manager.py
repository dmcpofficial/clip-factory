from __future__ import annotations

import os
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import BASE_DIR, settings
from db.database import get_sync_db
from modules.downloader import VIDEO_EXTENSIONS

_SCAN_CACHE_LOCK = threading.Lock()
_SCAN_CACHE_TS: float = 0.0
_SCAN_CACHE_VAL: dict[str, Any] | None = None
_QUICK_DISK_TS: float = 0.0
_QUICK_DISK_VAL: dict[str, Any] | None = None


def invalidate_storage_cache() -> None:
    global _SCAN_CACHE_TS, _SCAN_CACHE_VAL, _QUICK_DISK_TS, _QUICK_DISK_VAL
    with _SCAN_CACHE_LOCK:
        _SCAN_CACHE_TS = 0.0
        _SCAN_CACHE_VAL = None
        _QUICK_DISK_TS = 0.0
        _QUICK_DISK_VAL = None


# Exact Chromium cache folder paths relative to a Playwright profile root that are safe to clear
# (NEVER touches Cookies, Network, Local Storage, Session Storage, IndexedDB, Login Data, or Extensions)
SAFE_CHROMIUM_CACHE_RELPATHS: tuple[tuple[str, ...], ...] = (
    ("Default", "Cache"),
    ("Default", "Code Cache"),
    ("Default", "GPUCache"),
    ("Default", "DawnGraphiteCache"),
    ("Default", "DawnWebGPUCache"),
    ("GrShaderCache",),
    ("ShaderCache",),
    ("GraphiteDawnCache",),
)

TEMP_EXTENSIONS = {".part", ".ytdl", ".temp", ".tmp"}

ACTIVE_SOURCE_STATUSES = {"pending", "downloading", "transcribing"}
PROTECTED_CLIP_STATUSES = {"planned", "rendering", "ready_for_review", "saved", "approved", "uploading"}
REJECTED_FAILED_STATUSES = {"rejected", "failed"}
UPLOADED_SUBMITTED_STATUSES = {"uploaded", "submitted"}


# ---------------------------------------------------------------------------
# Low-level fast iterative, symlink-safe os.scandir() helpers
# ---------------------------------------------------------------------------
def _iter_files(root: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """Iterative, symlink-safe file walker using os.scandir()."""
    if not root.exists() or not root.is_dir():
        return
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            yield Path(entry.path), st
                    except OSError:
                        continue
        except OSError:
            continue


def _dir_size_and_count(root: Path) -> tuple[int, int]:
    total_bytes = 0
    count = 0
    for _, st in _iter_files(root):
        total_bytes += int(st.st_size)
        count += 1
    return total_bytes, count


def _norm_key(p: Path | str) -> str:
    try:
        return os.path.normcase(str(Path(p).resolve()))
    except Exception:
        return os.path.normcase(str(p))


def _is_within(path: Path, parent: Path) -> bool:
    try:
        resolved = path.resolve()
        parent_res = parent.resolve()
        return resolved == parent_res or parent_res in resolved.parents
    except Exception:
        return False


def _is_brand_asset_path(path: Path) -> bool:
    try:
        rel = path.resolve().relative_to(settings.raw_videos_dir.resolve())
        return bool(rel.parts) and rel.parts[0].startswith("brand_camp_")
    except Exception:
        return False


def _fmt_size(num_bytes: int) -> str:
    b = max(0, int(num_bytes))
    if b >= 1024 ** 3:
        return f"{b / (1024 ** 3):.2f} GB"
    if b >= 1024 ** 2:
        return f"{b / (1024 ** 2):.1f} MB"
    if b >= 1024:
        return f"{b / 1024:.0f} KB"
    return f"{b} B"


def _fmt_age(mtime: float, now: float) -> tuple[float, str]:
    age_sec = max(0.0, now - mtime)
    age_days = age_sec / 86400.0
    if age_sec < 3600:
        mins = max(1, int(age_sec // 60))
        return round(age_days, 2), f"{mins}m ago"
    if age_sec < 86400:
        hrs = int(age_sec // 3600)
        return round(age_days, 2), f"{hrs}h ago"
    days = int(age_sec // 86400)
    return round(age_days, 1), f"{days}d ago"


def _parse_iso_age_days(ts_str: str | None, fallback_mtime: float, now: float) -> float:
    if ts_str:
        raw = str(ts_str).strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(raw[:19], fmt).replace(tzinfo=timezone.utc)
                return max(0.0, (now - dt.timestamp()) / 86400.0)
            except Exception:
                continue
    return max(0.0, (now - fallback_mtime) / 86400.0)


def _is_profile_locked(profile_dir: Path) -> bool:
    """
    Detect whether a Chrome/Playwright profile is currently open without modifying it.
    On Windows, Chrome holds an exclusive OS lock on `lockfile` (or `SingletonLock`) while running.
    """
    if not profile_dir.exists():
        return False
    for lock_name in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
        if (profile_dir / lock_name).exists():
            return True
    lockfile = profile_dir / "lockfile"
    if lockfile.exists():
        try:
            # Attempt a non-destructive exclusive rename-in-place test on Windows
            with open(lockfile, "a+b"):
                pass
        except OSError:
            return True
    # Also check Chrome's cache index lock if present
    cache_index = profile_dir / "Default" / "Cache" / "Cache_Data" / "index"
    if cache_index.exists():
        try:
            with open(cache_index, "r+b"):
                pass
        except OSError:
            return True
    return False


# ---------------------------------------------------------------------------
# Persistent Storage Settings (SQLite app_settings + config.py fallback)
# ---------------------------------------------------------------------------
def _ensure_settings_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )


def get_storage_settings() -> dict[str, Any]:
    """Read storage auto-cleanup & low-disk guard rules from SQLite (with config.py defaults)."""
    defaults: dict[str, Any] = {
        "min_free_disk_gb": float(settings.min_free_disk_gb),
        "auto_clean_raw_sources": bool(settings.auto_clean_raw_sources),
        "auto_clean_rejected_days": int(settings.auto_clean_rejected_days),
        "auto_clean_uploaded_days": int(settings.auto_clean_uploaded_days),
        "auto_clean_rejected_enabled": True,
        "auto_clean_uploaded_enabled": True,
    }
    try:
        conn = get_sync_db()
        try:
            _ensure_settings_table(conn)
            rows = conn.execute(
                "SELECT key, value FROM app_settings WHERE key LIKE 'storage_%'"
            ).fetchall()
            kv = {str(r["key"]): str(r["value"]) for r in rows}
        finally:
            conn.close()
    except Exception:
        kv = {}

    def _get_float(k: str, fb: float, lo: float, hi: float) -> float:
        try:
            return max(lo, min(hi, float(kv[k]))) if k in kv else fb
        except Exception:
            return fb

    def _get_int(k: str, fb: int, lo: int, hi: int) -> int:
        try:
            return max(lo, min(hi, int(float(kv[k])))) if k in kv else fb
        except Exception:
            return fb

    def _get_bool(k: str, fb: bool) -> bool:
        if k not in kv:
            return fb
        return kv[k].strip().lower() in ("1", "true", "yes", "on")

    return {
        "min_free_disk_gb": round(_get_float("storage_min_free_disk_gb", defaults["min_free_disk_gb"], 1.0, 500.0), 1),
        "auto_clean_raw_sources": _get_bool("storage_auto_clean_raw_sources", defaults["auto_clean_raw_sources"]),
        "auto_clean_rejected_days": _get_int("storage_auto_clean_rejected_days", defaults["auto_clean_rejected_days"], 0, 365),
        "auto_clean_uploaded_days": _get_int("storage_auto_clean_uploaded_days", defaults["auto_clean_uploaded_days"], 0, 365),
        "auto_clean_rejected_enabled": _get_bool("storage_auto_clean_rejected_enabled", defaults["auto_clean_rejected_enabled"]),
        "auto_clean_uploaded_enabled": _get_bool("storage_auto_clean_uploaded_enabled", defaults["auto_clean_uploaded_enabled"]),
    }


def save_storage_settings(
    *,
    min_free_disk_gb: float,
    auto_clean_raw_sources: bool,
    auto_clean_rejected_days: int,
    auto_clean_uploaded_days: int,
    auto_clean_rejected_enabled: bool = True,
    auto_clean_uploaded_enabled: bool = True,
) -> dict[str, Any]:
    """Persist storage settings to SQLite app_settings and sync in-memory config."""
    min_gb = round(max(1.0, min(500.0, float(min_free_disk_gb))), 1)
    rej_days = max(0, min(365, int(auto_clean_rejected_days)))
    up_days = max(0, min(365, int(auto_clean_uploaded_days)))

    pairs = {
        "storage_min_free_disk_gb": str(min_gb),
        "storage_auto_clean_raw_sources": "1" if auto_clean_raw_sources else "0",
        "storage_auto_clean_rejected_days": str(rej_days),
        "storage_auto_clean_uploaded_days": str(up_days),
        "storage_auto_clean_rejected_enabled": "1" if auto_clean_rejected_enabled else "0",
        "storage_auto_clean_uploaded_enabled": "1" if auto_clean_uploaded_enabled else "0",
    }
    conn = get_sync_db()
    try:
        _ensure_settings_table(conn)
        for k, v in pairs.items():
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = datetime('now')
                """,
                (k, v),
            )
        conn.commit()
    finally:
        conn.close()

    # Keep runtime settings aligned
    settings.min_free_disk_gb = min_gb
    settings.auto_clean_raw_sources = bool(auto_clean_raw_sources)
    settings.auto_clean_source_when_rendered = bool(auto_clean_raw_sources)
    settings.auto_clean_rejected_days = rej_days
    settings.auto_clean_uploaded_days = up_days
    return get_storage_settings()


# ---------------------------------------------------------------------------
# Drive Usage & Low-Disk Safety Guard
# ---------------------------------------------------------------------------
def _drive_label_for(path: Path) -> str:
    resolved = path.resolve()
    if resolved.drive:
        return f"{resolved.drive}\\"
    return str(resolved.anchor or "/")


def get_drive_usage(target_path: Path | None = None, *, min_free_gb: float | None = None) -> dict[str, Any]:
    """Return shutil.disk_usage() stats for the project/storage drive."""
    path = target_path or settings.storage_dir
    if not path.exists():
        path = BASE_DIR
    usage = shutil.disk_usage(path)
    total_gb = usage.total / (1024 ** 3)
    used_gb = usage.used / (1024 ** 3)
    free_gb = usage.free / (1024 ** 3)
    used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 0.0
    guard_gb = float(min_free_gb) if min_free_gb is not None else float(get_storage_settings()["min_free_disk_gb"])

    if free_gb < max(guard_gb, 5.0):
        tone = "critical"
    elif free_gb < 15.0:
        tone = "warn"
    else:
        tone = "ok"

    return {
        "drive": _drive_label_for(path),
        "path": str(path.resolve()),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "total_gb": round(total_gb, 2),
        "used_gb": round(used_gb, 2),
        "free_gb": round(free_gb, 1),
        "free_gb_exact": round(free_gb, 2),
        "used_pct": round(used_pct, 1),
        "min_free_disk_gb": round(guard_gb, 1),
        "status_tone": tone,
        "below_guard": free_gb < guard_gb,
    }


def get_quick_disk_summary(*, force: bool = False) -> dict[str, Any]:
    """Ultra-fast (<0.1ms cached, 4s TTL) disk check for the Top Bar pill & /api/health polling."""
    global _QUICK_DISK_TS, _QUICK_DISK_VAL
    now = time.monotonic()
    if not force and _QUICK_DISK_VAL is not None and (now - _QUICK_DISK_TS) < 4.0:
        return _QUICK_DISK_VAL
    try:
        cfg = get_storage_settings()
        val = get_drive_usage(settings.storage_dir, min_free_gb=cfg["min_free_disk_gb"])
        _QUICK_DISK_TS = now
        _QUICK_DISK_VAL = val
        return val
    except Exception:
        return {
            "drive": "",
            "total_gb": 0.0,
            "used_gb": 0.0,
            "free_gb": 0.0,
            "used_pct": 0.0,
            "min_free_disk_gb": float(settings.min_free_disk_gb),
            "status_tone": "ok",
            "below_guard": False,
        }


def check_low_disk_guard() -> tuple[bool, dict[str, Any]]:
    """Return (is_low_disk, drive_info). Used by RenderWorker before any download or render."""
    cfg = get_storage_settings()
    info = get_drive_usage(settings.storage_dir, min_free_gb=cfg["min_free_disk_gb"])
    return bool(info["below_guard"]), info


# ---------------------------------------------------------------------------
# Full Storage Scanner
# ---------------------------------------------------------------------------
def _ensure_storage_columns(conn: sqlite3.Connection) -> None:
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(source_videos)").fetchall()}
    if "file_cleaned" not in cols:
        conn.execute("ALTER TABLE source_videos ADD COLUMN file_cleaned INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "UPDATE source_videos SET file_cleaned = 1 WHERE status = 'cleaned' AND (local_path = '' OR local_path IS NULL)"
        )
        conn.commit()


def _load_db_maps(conn: sqlite3.Connection) -> dict[str, Any]:
    """Load source_videos, clips, and channels metadata into fast O(1) lookup maps."""
    _ensure_storage_columns(conn)
    sources_by_path: dict[str, dict[str, Any]] = {}
    sources_by_id: dict[int, dict[str, Any]] = {}
    active_raw_paths: set[str] = set()

    sv_rows = conn.execute(
        """
        SELECT sv.id, sv.campaign_id, sv.title, sv.source_url, sv.local_path, sv.status,
               COALESCE(sv.file_cleaned, 0) AS file_cleaned,
               (SELECT COUNT(*) FROM clips cl WHERE cl.source_video_id = sv.id AND cl.status IN ('planned', 'rendering')) AS unrendered_cnt,
               (SELECT COUNT(*) FROM clips cl WHERE cl.source_video_id = sv.id AND cl.status NOT IN ('rejected', 'failed')) AS valid_clips_cnt
        FROM source_videos sv
        """
    ).fetchall()
    for r in sv_rows:
        d = dict(r)
        sources_by_id[int(d["id"])] = d
        lp = str(d.get("local_path") or "").strip()
        if lp:
            nk = _norm_key(lp)
            sources_by_path[nk] = d
            if str(d["status"]) in ACTIVE_SOURCE_STATUSES or int(d["unrendered_cnt"]) > 0:
                active_raw_paths.add(nk)

    clips_by_rendered: dict[str, dict[str, Any]] = {}
    clips_by_clean: dict[str, dict[str, Any]] = {}
    clips_by_id: dict[int, dict[str, Any]] = {}
    active_review_clip_ids: set[int] = set()

    cl_rows = conn.execute(
        """
        SELECT cl.id, cl.campaign_id, cl.source_video_id, cl.title, cl.status,
               cl.rendered_path, COALESCE(cl.clean_path, '') AS clean_path,
               cl.subtitle_path, cl.uploaded_at, cl.submitted_at, cl.updated_at, cl.created_at,
               c.name AS campaign_name
        FROM clips cl
        LEFT JOIN campaigns c ON c.id = cl.campaign_id
        """
    ).fetchall()
    for r in cl_rows:
        d = dict(r)
        cid = int(d["id"])
        clips_by_id[cid] = d
        st = str(d["status"] or "").lower()
        if st in ("planned", "rendering", "ready_for_review", "saved"):
            active_review_clip_ids.add(cid)
        rp = str(d.get("rendered_path") or "").strip()
        if rp:
            clips_by_rendered[_norm_key(rp)] = d
        cp = str(d.get("clean_path") or "").strip()
        if cp:
            clips_by_clean[_norm_key(cp)] = d

    channels_by_slot: dict[str, dict[str, Any]] = {}
    for r in conn.execute("SELECT id, slot_code, name, platform, profile_dir FROM channels").fetchall():
        d = dict(r)
        channels_by_slot[str(d["slot_code"])] = d

    return {
        "sources_by_path": sources_by_path,
        "sources_by_id": sources_by_id,
        "active_raw_paths": active_raw_paths,
        "clips_by_rendered": clips_by_rendered,
        "clips_by_clean": clips_by_clean,
        "clips_by_id": clips_by_id,
        "active_review_clip_ids": active_review_clip_ids,
        "channels_by_slot": channels_by_slot,
    }


def scan_storage(*, force: bool = False) -> dict[str, Any]:
    """
    Perform a fast, symlink-safe scan of all Clip Factory directories, SQLite status buckets,
    Playwright browser caches, Hugging Face/Whisper cache, and Top 15 largest files.
    Uses a 15s TTL cache so sidebar tab switching is instant; pass `force=True` on Refresh Scan.
    """
    global _SCAN_CACHE_TS, _SCAN_CACHE_VAL
    mono_now = time.monotonic()
    if not force:
        with _SCAN_CACHE_LOCK:
            if _SCAN_CACHE_VAL is not None and (mono_now - _SCAN_CACHE_TS) < 15.0:
                return _SCAN_CACHE_VAL
    now = time.time()
    cfg = get_storage_settings()
    uploaded_days = int(cfg["auto_clean_uploaded_days"])
    drive = get_drive_usage(settings.storage_dir, min_free_gb=cfg["min_free_disk_gb"])

    conn = get_sync_db()
    try:
        maps = _load_db_maps(conn)
    finally:
        conn.close()

    sources_by_path = maps["sources_by_path"]
    active_raw_paths = maps["active_raw_paths"]
    clips_by_rendered = maps["clips_by_rendered"]
    clips_by_clean = maps["clips_by_clean"]
    clips_by_id = maps["clips_by_id"]
    active_review_clip_ids = maps["active_review_clip_ids"]
    channels_by_slot = maps["channels_by_slot"]

    # Track extra configured media drives if any source resides outside the project drive
    extra_drives: list[dict[str, Any]] = []
    seen_drives = {drive["drive"].lower()}
    for sv in maps["sources_by_id"].values():
        lp = str(sv.get("local_path") or "").strip()
        if lp:
            p = Path(lp)
            if p.exists():
                dl = _drive_label_for(p).lower()
                if dl and dl not in seen_drives:
                    seen_drives.add(dl)
                    try:
                        extra_drives.append(get_drive_usage(p.parent, min_free_gb=cfg["min_free_disk_gb"]))
                    except Exception:
                        pass

    largest_candidates: list[dict[str, Any]] = []

    def _add_candidate(
        path: Path,
        st: os.stat_result,
        *,
        category: str,
        file_type: str,
        status_label: str,
        linked_ref: str,
        protected: bool,
        protect_reason: str = "",
    ) -> None:
        sz = int(st.st_size)
        if sz <= 0:
            return
        try:
            rel_path = str(path.resolve().relative_to(BASE_DIR.resolve())).replace("\\", "/")
        except Exception:
            return
        age_days, age_label = _fmt_age(float(st.st_mtime), now)
        largest_candidates.append(
            {
                "name": path.name,
                "rel_path": rel_path,
                "category": category,
                "file_type": file_type,
                "status_label": status_label,
                "linked_ref": linked_ref,
                "size_bytes": sz,
                "size_mb": round(sz / 1048576.0, 1),
                "size_fmt": _fmt_size(sz),
                "age_days": age_days,
                "age_label": age_label,
                "protected": protected,
                "protect_reason": protect_reason,
            }
        )

    # ------------------------------------------------------------------
    # 1. Raw Downloaded Source Videos (storage/raw_videos/)
    # ------------------------------------------------------------------
    raw_total_bytes = 0
    raw_total_files = 0
    raw_reclaim_bytes = 0
    raw_reclaim_files = 0
    raw_protected_bytes = 0
    raw_protected_files = 0
    brand_assets_bytes = 0
    brand_assets_files = 0

    temp_total_bytes = 0
    temp_total_files = 0
    temp_reclaim_bytes = 0
    temp_reclaim_files = 0
    temp_protected_bytes = 0
    temp_protected_files = 0
    temp_parts_bytes = 0
    temp_parts_files = 0

    for fp, st in _iter_files(settings.raw_videos_dir):
        sz = int(st.st_size)
        ext = fp.suffix.lower()
        if _is_brand_asset_path(fp):
            brand_assets_bytes += sz
            brand_assets_files += 1
            continue
        if ext in TEMP_EXTENSIONS:
            temp_total_bytes += sz
            temp_total_files += 1
            temp_parts_bytes += sz
            temp_parts_files += 1
            nk = _norm_key(fp)
            is_act = nk in active_raw_paths
            if is_act:
                temp_protected_bytes += sz
                temp_protected_files += 1
            else:
                temp_reclaim_bytes += sz
                temp_reclaim_files += 1
            _add_candidate(
                fp, st,
                category="Temp / Cache",
                file_type="Partial Download",
                status_label="ACTIVE" if is_act else "TEMP",
                linked_ref="Raw download temp",
                protected=is_act,
                protect_reason="Active download" if is_act else "",
            )
            continue

        raw_total_bytes += sz
        raw_total_files += 1
        nk = _norm_key(fp)
        sv = sources_by_path.get(nk)
        if sv:
            sv_status = str(sv["status"] or "").lower()
            unrendered = int(sv["unrendered_cnt"] or 0)
            is_prot = (nk in active_raw_paths) or (sv_status in ACTIVE_SOURCE_STATUSES) or (unrendered > 0)
            linked = f"Source #{sv['id']}" + (f" ({str(sv['title'])[:28]})" if sv.get("title") else "")
            if is_prot:
                status_lbl = f"{sv_status.upper()}" if sv_status in ACTIVE_SOURCE_STATUSES else f"{unrendered} PENDING CLIPS"
                reason = "Needed by active or unrendered clips"
            else:
                status_lbl = "RENDERED (RECLAIMABLE)"
                reason = ""
        else:
            # Orphan file inside storage/raw_videos/ not referenced by active source
            is_prot = nk in active_raw_paths
            linked = "Unlinked raw video"
            status_lbl = "ORPHAN RAW"
            reason = "Active source" if is_prot else ""

        if is_prot:
            raw_protected_bytes += sz
            raw_protected_files += 1
        else:
            raw_reclaim_bytes += sz
            raw_reclaim_files += 1

        _add_candidate(
            fp, st,
            category="Raw Source Video",
            file_type=ext.lstrip(".").upper() or "FILE",
            status_label=status_lbl,
            linked_ref=linked,
            protected=is_prot,
            protect_reason=reason,
        )

    # ------------------------------------------------------------------
    # 2. Rendered Clips (by SQLite status) + Pre-burn Clean Caches
    # ------------------------------------------------------------------
    clip_buckets: dict[str, dict[str, int]] = {
        "READY_FOR_REVIEW": {"files": 0, "bytes": 0},
        "SAVED": {"files": 0, "bytes": 0},
        "APPROVED_QUEUED": {"files": 0, "bytes": 0},
        "UPLOADED_SUBMITTED": {"files": 0, "bytes": 0, "reclaim_files": 0, "reclaim_bytes": 0},
        "REJECTED_FAILED": {"files": 0, "bytes": 0},
        "ORPHANED": {"files": 0, "bytes": 0},
    }
    clips_total_bytes = 0
    clips_total_files = 0
    preburn_total_bytes = 0
    preburn_total_files = 0
    preburn_reclaim_bytes = 0
    preburn_reclaim_files = 0

    for fp, st in _iter_files(settings.rendered_clips_dir):
        sz = int(st.st_size)
        nk = _norm_key(fp)
        name_low = fp.name.lower()

        # Pre-burn clean caches (`clip_<id>_clean.mp4`) belong in Category 3 (Temp / Pre-burn)
        if name_low.endswith("_clean.mp4"):
            temp_total_bytes += sz
            temp_total_files += 1
            preburn_total_bytes += sz
            preburn_total_files += 1

            cl = clips_by_clean.get(nk)
            cid = int(cl["id"]) if cl else -1
            if cid < 0 and name_low.startswith("clip_"):
                cid_str = fp.stem.replace("clip_", "").replace("_clean", "")
                if cid_str.isdigit():
                    cid = int(cid_str)
                    cl = clips_by_id.get(cid)

            is_prot = cid in active_review_clip_ids
            if is_prot:
                temp_protected_bytes += sz
                temp_protected_files += 1
            else:
                temp_reclaim_bytes += sz
                temp_reclaim_files += 1
                preburn_reclaim_bytes += sz
                preburn_reclaim_files += 1

            _add_candidate(
                fp, st,
                category="Pre-Burn Cache",
                file_type="CLEAN MP4",
                status_label="FAST RE-BURN CACHE" if is_prot else "STALE PRE-BURN",
                linked_ref=f"Clip #{cid}" if cid > 0 else "Orphan pre-burn",
                protected=is_prot,
                protect_reason="Used for instant Fast Re-burn on Review Queue" if is_prot else "",
            )
            continue

        # Standard rendered clips
        clips_total_bytes += sz
        clips_total_files += 1
        cl = clips_by_rendered.get(nk)
        if not cl and name_low.startswith("clip_") and fp.suffix.lower() == ".mp4":
            stem_id = fp.stem.replace("clip_", "")
            if stem_id.isdigit():
                maybe_cl = clips_by_id.get(int(stem_id))
                # Only link if DB clip still points to this file or doesn't point elsewhere
                if maybe_cl and (not maybe_cl.get("rendered_path") or _norm_key(maybe_cl["rendered_path"]) == nk):
                    cl = maybe_cl

        if not cl:
            clip_buckets["ORPHANED"]["files"] += 1
            clip_buckets["ORPHANED"]["bytes"] += sz
            temp_reclaim_bytes += sz
            temp_reclaim_files += 1
            _add_candidate(
                fp, st,
                category="Rendered Clip",
                file_type="ORPHAN MP4",
                status_label="ORPHANED",
                linked_ref="Not in database",
                protected=False,
            )
            continue

        cst = str(cl["status"] or "").lower()
        cid = int(cl["id"])
        ctitle = str(cl.get("title") or "")[:28]
        linked = f"Clip #{cid}" + (f" ({ctitle})" if ctitle else "")

        if cst == "ready_for_review":
            clip_buckets["READY_FOR_REVIEW"]["files"] += 1
            clip_buckets["READY_FOR_REVIEW"]["bytes"] += sz
            is_prot, lbl, reason = True, "READY FOR REVIEW", "Waiting in Review Queue"
        elif cst == "saved":
            clip_buckets["SAVED"]["files"] += 1
            clip_buckets["SAVED"]["bytes"] += sz
            is_prot, lbl, reason = True, "SAVED", "Saved in Review Queue"
        elif cst in ("approved", "uploading", "planned", "rendering"):
            clip_buckets["APPROVED_QUEUED"]["files"] += 1
            clip_buckets["APPROVED_QUEUED"]["bytes"] += sz
            is_prot, lbl, reason = True, cst.upper(), "Active / queued for upload"
        elif cst in UPLOADED_SUBMITTED_STATUSES:
            clip_buckets["UPLOADED_SUBMITTED"]["files"] += 1
            clip_buckets["UPLOADED_SUBMITTED"]["bytes"] += sz
            age_d = _parse_iso_age_days(cl.get("uploaded_at") or cl.get("updated_at"), float(st.st_mtime), now)
            is_old = age_d >= uploaded_days
            if is_old:
                clip_buckets["UPLOADED_SUBMITTED"]["reclaim_files"] += 1
                clip_buckets["UPLOADED_SUBMITTED"]["reclaim_bytes"] += sz
            is_prot = False
            lbl = f"{cst.upper()} ({int(age_d)}d)"
            reason = ""
        elif cst in REJECTED_FAILED_STATUSES:
            clip_buckets["REJECTED_FAILED"]["files"] += 1
            clip_buckets["REJECTED_FAILED"]["bytes"] += sz
            is_prot, lbl, reason = False, cst.upper(), ""
        else:
            clip_buckets["ORPHANED"]["files"] += 1
            clip_buckets["ORPHANED"]["bytes"] += sz
            is_prot, lbl, reason = False, cst.upper() or "UNKNOWN", ""

        _add_candidate(
            fp, st,
            category="Rendered Clip",
            file_type="MP4",
            status_label=lbl,
            linked_ref=linked,
            protected=is_prot,
            protect_reason=reason,
        )

    # ------------------------------------------------------------------
    # 3. Stock B-Roll Cache & Any Temp Folder (assets/broll*, storage/tmp)
    # ------------------------------------------------------------------
    broll_bytes = 0
    broll_files = 0
    for bdir in (
        settings.assets_dir / "broll",
        settings.assets_dir / "broll_videos",
        settings.storage_dir / "tmp",
        settings.storage_dir / "temp",
    ):
        for fp, st in _iter_files(bdir):
            sz = int(st.st_size)
            broll_bytes += sz
            broll_files += 1
            temp_total_bytes += sz
            temp_total_files += 1
            temp_reclaim_bytes += sz
            temp_reclaim_files += 1
            _add_candidate(
                fp, st,
                category="Stock B-Roll Cache",
                file_type=fp.suffix.lstrip(".").upper() or "CACHE",
                status_label="CACHE",
                linked_ref=bdir.name,
                protected=False,
            )

    # ------------------------------------------------------------------
    # 4. Playwright Browser Profiles (Total vs Safely Clearable Cache)
    # ------------------------------------------------------------------
    profiles_total_bytes = 0
    profiles_total_files = 0
    profiles_cache_bytes = 0
    profiles_cache_files = 0
    profile_items: list[dict[str, Any]] = []

    if settings.profiles_dir.exists():
        for entry in sorted(settings.profiles_dir.iterdir(), key=lambda x: x.name.lower()):
            if not entry.is_dir() or entry.is_symlink():
                continue
            p_bytes, p_files = _dir_size_and_count(entry)
            c_bytes = 0
            c_files = 0
            for rel_parts in SAFE_CHROMIUM_CACHE_RELPATHS:
                cdir = entry.joinpath(*rel_parts)
                if cdir.exists() and cdir.is_dir() and not cdir.is_symlink():
                    b, f = _dir_size_and_count(cdir)
                    c_bytes += b
                    c_files += f
            locked = _is_profile_locked(entry)
            ch_info = channels_by_slot.get(entry.name)
            label = "Content Rewards Session" if entry.name == "cr_session" else (
                f"{entry.name} — {ch_info['name']}" if ch_info else entry.name
            )
            profiles_total_bytes += p_bytes
            profiles_total_files += p_files
            profiles_cache_bytes += c_bytes
            profiles_cache_files += c_files
            profile_items.append(
                {
                    "slot": entry.name,
                    "label": label,
                    "total_bytes": p_bytes,
                    "total_fmt": _fmt_size(p_bytes),
                    "cache_bytes": c_bytes,
                    "cache_fmt": _fmt_size(c_bytes),
                    "cache_files": c_files,
                    "in_use": locked,
                }
            )
        profile_items.sort(key=lambda x: x["total_bytes"], reverse=True)

    # ------------------------------------------------------------------
    # 5. Database, Logs, Transcripts, Subtitles & Brand Assets
    # ------------------------------------------------------------------
    db_bytes = 0
    db_files = 0
    for db_name in ("clip_factory.db", "clip_factory.db-wal", "clip_factory.db-shm"):
        p = settings.storage_dir / db_name
        if p.exists() and p.is_file():
            try:
                db_bytes += p.stat().st_size
                db_files += 1
            except OSError:
                pass
    tr_bytes, tr_files = _dir_size_and_count(settings.transcripts_dir)
    sub_bytes, sub_files = _dir_size_and_count(settings.subtitles_dir)
    logs_bytes, logs_files = _dir_size_and_count(settings.storage_dir / "logs")
    meta_total_bytes = db_bytes + tr_bytes + sub_bytes + logs_bytes + brand_assets_bytes
    meta_total_files = db_files + tr_files + sub_files + logs_files + brand_assets_files

    # ------------------------------------------------------------------
    # 6. Hugging Face / Whisper Model Cache (~/.cache/huggingface/hub)
    # ------------------------------------------------------------------
    hf_hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    hf_bytes, hf_files = _dir_size_and_count(hf_hub_dir)

    # Totals & Shares
    # Note: orphaned MP4s in rendered_clips were added to temp_reclaim_bytes for the Temp/Orphans button,
    # so avoid double-counting them in clip_factory_total_bytes or reclaimable_total_bytes.
    orphan_bytes = clip_buckets["ORPHANED"]["bytes"]
    orphan_files = clip_buckets["ORPHANED"]["files"]

    clip_factory_total_bytes = (
        raw_total_bytes
        + clips_total_bytes
        + temp_total_bytes
        + profiles_total_bytes
        + meta_total_bytes
    )
    clip_factory_share_pct = (
        round(clip_factory_total_bytes / drive["total_bytes"] * 100.0, 2)
        if drive["total_bytes"] > 0
        else 0.0
    )
    other_used_bytes = max(0, drive["used_bytes"] - clip_factory_total_bytes)
    other_used_pct = (
        round(other_used_bytes / drive["total_bytes"] * 100.0, 2)
        if drive["total_bytes"] > 0
        else 0.0
    )

    rejected_bytes = clip_buckets["REJECTED_FAILED"]["bytes"]
    rejected_files = clip_buckets["REJECTED_FAILED"]["files"]
    uploaded_reclaim_bytes = clip_buckets["UPLOADED_SUBMITTED"]["reclaim_bytes"]
    uploaded_reclaim_files = clip_buckets["UPLOADED_SUBMITTED"]["reclaim_files"]

    # Total reclaimable across all 5 safe cleanup buttons (zero double counting)
    reclaimable_total_bytes = (
        raw_reclaim_bytes
        + rejected_bytes
        + uploaded_reclaim_bytes
        + temp_reclaim_bytes  # includes stale pre-burn + broll + .part + orphaned MP4s
        + profiles_cache_bytes
    )

    largest_candidates.sort(key=lambda x: x["size_bytes"], reverse=True)
    largest_files = largest_candidates[:15]

    result = {
        "scanned_at": datetime.now().strftime("%H:%M:%S"),
        "drive": drive,
        "extra_drives": extra_drives,
        "settings": cfg,
        "clip_factory_total_bytes": clip_factory_total_bytes,
        "clip_factory_total_gb": round(clip_factory_total_bytes / (1024 ** 3), 2),
        "clip_factory_total_fmt": _fmt_size(clip_factory_total_bytes),
        "clip_factory_share_pct": clip_factory_share_pct,
        "other_used_gb": round(other_used_bytes / (1024 ** 3), 2),
        "other_used_pct": other_used_pct,
        "reclaimable_total_bytes": reclaimable_total_bytes,
        "reclaimable_total_gb": round(reclaimable_total_bytes / (1024 ** 3), 2),
        "reclaimable_total_fmt": _fmt_size(reclaimable_total_bytes),
        "categories": {
            "raw_sources": {
                "title": "Raw Downloaded Source Videos",
                "total_bytes": raw_total_bytes,
                "total_fmt": _fmt_size(raw_total_bytes),
                "total_files": raw_total_files,
                "reclaim_bytes": raw_reclaim_bytes,
                "reclaim_fmt": _fmt_size(raw_reclaim_bytes),
                "reclaim_files": raw_reclaim_files,
                "protected_bytes": raw_protected_bytes,
                "protected_fmt": _fmt_size(raw_protected_bytes),
                "protected_files": raw_protected_files,
            },
            "rendered_clips": {
                "title": "Rendered Clips",
                "total_bytes": clips_total_bytes,
                "total_fmt": _fmt_size(clips_total_bytes),
                "total_files": clips_total_files,
                "buckets": {
                    k: {
                        "files": v["files"],
                        "bytes": v["bytes"],
                        "fmt": _fmt_size(v["bytes"]),
                        **({
                            "reclaim_files": v["reclaim_files"],
                            "reclaim_bytes": v["reclaim_bytes"],
                            "reclaim_fmt": _fmt_size(v["reclaim_bytes"]),
                        } if "reclaim_files" in v else {}),
                    }
                    for k, v in clip_buckets.items()
                },
                "rejected_reclaim_bytes": rejected_bytes,
                "rejected_reclaim_fmt": _fmt_size(rejected_bytes),
                "rejected_reclaim_files": rejected_files,
                "uploaded_reclaim_bytes": uploaded_reclaim_bytes,
                "uploaded_reclaim_fmt": _fmt_size(uploaded_reclaim_bytes),
                "uploaded_reclaim_files": uploaded_reclaim_files,
                "uploaded_days": uploaded_days,
            },
            "temp_cache": {
                "title": "Temp / Pre-Burn / Stock B-Roll Cache",
                "total_bytes": temp_total_bytes + orphan_bytes,
                "total_fmt": _fmt_size(temp_total_bytes + orphan_bytes),
                "total_files": temp_total_files + orphan_files,
                "reclaim_bytes": temp_reclaim_bytes,
                "reclaim_fmt": _fmt_size(temp_reclaim_bytes),
                "reclaim_files": temp_reclaim_files,
                "protected_bytes": temp_protected_bytes,
                "protected_fmt": _fmt_size(temp_protected_bytes),
                "protected_files": temp_protected_files,
                "preburn_fmt": _fmt_size(preburn_total_bytes),
                "preburn_reclaim_fmt": _fmt_size(preburn_reclaim_bytes),
                "preburn_reclaim_files": preburn_reclaim_files,
                "broll_fmt": _fmt_size(broll_bytes),
                "broll_files": broll_files,
                "orphan_fmt": _fmt_size(orphan_bytes),
                "orphan_files": orphan_files,
                "parts_fmt": _fmt_size(temp_parts_bytes),
                "parts_files": temp_parts_files,
                "orphan_and_parts_fmt": _fmt_size(orphan_bytes + temp_parts_bytes),
            },
            "browser_profiles": {
                "title": "Playwright Browser Profiles",
                "total_bytes": profiles_total_bytes,
                "total_fmt": _fmt_size(profiles_total_bytes),
                "total_files": profiles_total_files,
                "cache_bytes": profiles_cache_bytes,
                "cache_fmt": _fmt_size(profiles_cache_bytes),
                "cache_files": profiles_cache_files,
                "session_data_fmt": _fmt_size(max(0, profiles_total_bytes - profiles_cache_bytes)),
                "profiles": profile_items,
                "any_locked": any(p["in_use"] for p in profile_items),
            },
            "db_logs_transcripts": {
                "title": "Database, Logs & Transcripts",
                "total_bytes": meta_total_bytes,
                "total_fmt": _fmt_size(meta_total_bytes),
                "total_files": meta_total_files,
                "db_fmt": _fmt_size(db_bytes),
                "transcripts_fmt": _fmt_size(tr_bytes),
                "transcripts_files": tr_files,
                "subtitles_fmt": _fmt_size(sub_bytes),
                "subtitles_files": sub_files,
                "brand_assets_fmt": _fmt_size(brand_assets_bytes),
                "brand_assets_files": brand_assets_files,
            },
            "hf_whisper_cache": {
                "title": "Hugging Face / Whisper Model Cache",
                "path": str(hf_hub_dir),
                "exists": hf_hub_dir.exists(),
                "total_bytes": hf_bytes,
                "total_fmt": _fmt_size(hf_bytes),
                "total_files": hf_files,
            },
        },
        "largest_files": largest_files,
    }
    with _SCAN_CACHE_LOCK:
        _SCAN_CACHE_TS = time.monotonic()
        _SCAN_CACHE_VAL = result
    return result


# ---------------------------------------------------------------------------
# Safe Cleanup Actions (Strict DB & Worker Protection)
# ---------------------------------------------------------------------------
def _prune_empty_dirs(root: Path, *, skip_brand_assets: bool = False) -> None:
    if not root.exists():
        return
    dirs: list[Path] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False) and not entry.is_symlink():
                        p = Path(entry.path)
                        if skip_brand_assets and _is_brand_asset_path(p):
                            continue
                        dirs.append(p)
                        stack.append(p)
        except OSError:
            continue
    for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def clean_raw_sources(*, only_completed: bool = True) -> dict[str, Any]:
    """
    Delete Raw Downloaded Source Videos whose planned clips are all rendered
    (never touches active DOWNLOADING/TRANSCRIBING/RENDERING jobs, external local files,
    or brand_camp_* logos). Keeps transcript JSON and marks source_videos.file_cleaned = 1.
    """
    conn = get_sync_db()
    bytes_freed = 0
    files_deleted = 0
    sources_marked = 0
    cleaned_keys: set[str] = set()

    try:
        maps = _load_db_maps(conn)
        active_raw_paths = maps["active_raw_paths"]
        sources_by_path = maps["sources_by_path"]

        for sv in maps["sources_by_id"].values():
            sv_id = int(sv["id"])
            lp_str = str(sv.get("local_path") or "").strip()
            if not lp_str:
                continue
            lp = Path(lp_str)
            if not _is_within(lp, settings.raw_videos_dir) or _is_brand_asset_path(lp):
                continue
            if str(sv["status"]) in ACTIVE_SOURCE_STATUSES or int(sv["unrendered_cnt"]) > 0:
                continue
            nk = _norm_key(lp)
            if nk in active_raw_paths:
                continue
            # In auto/only_completed mode, ensure it has completed planning/rendering (or failed/cleaned)
            if only_completed and str(sv["status"]) not in ("planned", "cleaned", "failed"):
                continue

            if not lp.exists():
                conn.execute(
                    "UPDATE source_videos SET local_path = '', file_cleaned = 1, status = CASE WHEN status = 'planned' THEN 'cleaned' ELSE status END WHERE id = ?",
                    (sv_id,),
                )
                sources_marked += 1
                continue

            if nk not in cleaned_keys:
                try:
                    sz = lp.stat().st_size
                    lp.unlink(missing_ok=True)
                    bytes_freed += sz
                    files_deleted += 1
                    cleaned_keys.add(nk)
                except OSError:
                    continue

            conn.execute(
                "UPDATE source_videos SET local_path = '', file_cleaned = 1, status = CASE WHEN status = 'planned' THEN 'cleaned' ELSE status END WHERE id = ?",
                (sv_id,),
            )
            sources_marked += 1

        # Also clean orphan raw video files inside storage/raw_videos/ not referenced by any active DB source
        for fp, st in list(_iter_files(settings.raw_videos_dir)):
            if _is_brand_asset_path(fp):
                continue
            if fp.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            nk = _norm_key(fp)
            if nk in active_raw_paths or nk in cleaned_keys or nk in sources_by_path:
                continue
            try:
                sz = int(st.st_size)
                fp.unlink(missing_ok=True)
                bytes_freed += sz
                files_deleted += 1
                cleaned_keys.add(nk)
            except OSError:
                continue

        _prune_empty_dirs(settings.raw_videos_dir, skip_brand_assets=True)
        conn.commit()
    finally:
        conn.close()

    return {
        "ok": True,
        "action": "raw_sources",
        "files_deleted": files_deleted,
        "sources_marked": sources_marked,
        "bytes_freed": bytes_freed,
        "mb_freed": round(bytes_freed / 1048576.0, 1),
        "freed_fmt": _fmt_size(bytes_freed),
    }


def clean_rejected_failed_clips(*, min_age_days: int = 0) -> dict[str, Any]:
    """Delete rendered MP4 & pre-burn clean cache files for all REJECTED & FAILED clips (keeps SQLite records)."""
    now = time.time()
    min_days = max(0, int(min_age_days))
    conn = get_sync_db()
    bytes_freed = 0
    files_deleted = 0
    clips_cleaned = 0

    try:
        rows = conn.execute(
            """
            SELECT id, status, rendered_path, COALESCE(clean_path, '') AS clean_path, subtitle_path, updated_at
            FROM clips
            WHERE status IN ('rejected', 'failed')
            """
        ).fetchall()

        for r in rows:
            cid = int(r["id"])
            updated_at = r["updated_at"]
            deleted_any = False

            for col in ("rendered_path", "clean_path"):
                p_str = str(r[col] or "").strip()
                if not p_str:
                    continue
                p = Path(p_str)
                if not _is_within(p, settings.rendered_clips_dir):
                    continue
                if not p.exists():
                    deleted_any = True
                    continue
                try:
                    st = p.stat()
                    age_d = _parse_iso_age_days(updated_at, float(st.st_mtime), now)
                    if min_days > 0 and age_d < min_days:
                        continue
                    sz = int(st.st_size)
                    p.unlink(missing_ok=True)
                    bytes_freed += sz
                    files_deleted += 1
                    deleted_any = True
                except OSError:
                    continue

            # Also remove matching clip_{id}_clean.mp4 if it exists on disk even if clean_path column is empty
            fallback_clean = settings.rendered_clips_dir / f"clip_{cid}_clean.mp4"
            if fallback_clean.exists():
                try:
                    st = fallback_clean.stat()
                    age_d = _parse_iso_age_days(updated_at, float(st.st_mtime), now)
                    if min_days == 0 or age_d >= min_days:
                        bytes_freed += int(st.st_size)
                        fallback_clean.unlink(missing_ok=True)
                        files_deleted += 1
                        deleted_any = True
                except OSError:
                    pass

            if deleted_any:
                conn.execute("UPDATE clips SET rendered_path = '', clean_path = '' WHERE id = ?", (cid,))
                clips_cleaned += 1

        conn.commit()
    finally:
        conn.close()

    return {
        "ok": True,
        "action": "rejected_failed",
        "files_deleted": files_deleted,
        "clips_cleaned": clips_cleaned,
        "bytes_freed": bytes_freed,
        "mb_freed": round(bytes_freed / 1048576.0, 1),
        "freed_fmt": _fmt_size(bytes_freed),
    }


def clean_uploaded_clips(*, older_than_days: int | None = None) -> dict[str, Any]:
    """Delete rendered MP4 & pre-burn files for UPLOADED / SUBMITTED clips older than N days (keeps DB history & URLs)."""
    now = time.time()
    days = int(get_storage_settings()["auto_clean_uploaded_days"]) if older_than_days is None else max(0, int(older_than_days))
    conn = get_sync_db()
    bytes_freed = 0
    files_deleted = 0
    clips_cleaned = 0

    try:
        rows = conn.execute(
            """
            SELECT id, status, rendered_path, COALESCE(clean_path, '') AS clean_path, uploaded_at, updated_at
            FROM clips
            WHERE status IN ('uploaded', 'submitted')
              AND (rendered_path != '' OR COALESCE(clean_path, '') != '')
            """
        ).fetchall()

        for r in rows:
            cid = int(r["id"])
            ref_ts = r["uploaded_at"] or r["updated_at"]
            deleted_any = False

            for col in ("rendered_path", "clean_path"):
                p_str = str(r[col] or "").strip()
                if not p_str:
                    continue
                p = Path(p_str)
                if not _is_within(p, settings.rendered_clips_dir):
                    continue
                if not p.exists():
                    deleted_any = True
                    continue
                try:
                    st = p.stat()
                    age_d = _parse_iso_age_days(ref_ts, float(st.st_mtime), now)
                    if age_d < days:
                        continue
                    sz = int(st.st_size)
                    p.unlink(missing_ok=True)
                    bytes_freed += sz
                    files_deleted += 1
                    deleted_any = True
                except OSError:
                    continue

            if deleted_any:
                conn.execute("UPDATE clips SET rendered_path = '', clean_path = '' WHERE id = ?", (cid,))
                clips_cleaned += 1

        conn.commit()
    finally:
        conn.close()

    return {
        "ok": True,
        "action": "uploaded",
        "older_than_days": days,
        "files_deleted": files_deleted,
        "clips_cleaned": clips_cleaned,
        "bytes_freed": bytes_freed,
        "mb_freed": round(bytes_freed / 1048576.0, 1),
        "freed_fmt": _fmt_size(bytes_freed),
    }


def clean_temp_and_orphans(*, render_worker_idle: bool) -> dict[str, Any]:
    """
    Clean stale pre-burn caches, orphaned MP4s not in SQLite, partial downloads, and Stock B-Roll cache.
    ONLY runs when Render Worker is idle; protects Fast Re-burn caches of READY_FOR_REVIEW & SAVED clips.
    """
    if not render_worker_idle:
        return {
            "ok": False,
            "action": "temp_orphans",
            "files_deleted": 0,
            "bytes_freed": 0,
            "mb_freed": 0.0,
            "freed_fmt": "0 B",
            "skipped_reason": "Render Worker is currently active. Pause or wait for it to finish before cleaning temp & orphaned files.",
        }

    conn = get_sync_db()
    bytes_freed = 0
    files_deleted = 0

    try:
        maps = _load_db_maps(conn)
        active_raw_paths = maps["active_raw_paths"]
        clips_by_rendered = maps["clips_by_rendered"]
        clips_by_id = maps["clips_by_id"]
        active_review_clip_ids = maps["active_review_clip_ids"]

        # 1. Stale pre-burn caches + orphaned MP4s in rendered_clips/
        for fp, st in list(_iter_files(settings.rendered_clips_dir)):
            nk = _norm_key(fp)
            name_low = fp.name.lower()
            if name_low.endswith("_clean.mp4"):
                cid = -1
                if name_low.startswith("clip_"):
                    cid_str = fp.stem.replace("clip_", "").replace("_clean", "")
                    if cid_str.isdigit():
                        cid = int(cid_str)
                if cid in active_review_clip_ids:
                    continue
                try:
                    sz = int(st.st_size)
                    fp.unlink(missing_ok=True)
                    bytes_freed += sz
                    files_deleted += 1
                    if cid > 0:
                        conn.execute("UPDATE clips SET clean_path = '' WHERE id = ?", (cid,))
                except OSError:
                    pass
                continue

            # Orphaned MP4 not referenced by any SQLite clip
            if fp.suffix.lower() == ".mp4":
                if nk in clips_by_rendered:
                    continue
                if name_low.startswith("clip_"):
                    stem_id = fp.stem.replace("clip_", "")
                    if stem_id.isdigit() and int(stem_id) in clips_by_id:
                        continue
                try:
                    sz = int(st.st_size)
                    fp.unlink(missing_ok=True)
                    bytes_freed += sz
                    files_deleted += 1
                except OSError:
                    pass

        # 2. Partial download temp files inside raw_videos/
        for fp, st in list(_iter_files(settings.raw_videos_dir)):
            if _is_brand_asset_path(fp):
                continue
            if fp.suffix.lower() not in TEMP_EXTENSIONS:
                continue
            if _norm_key(fp) in active_raw_paths:
                continue
            try:
                sz = int(st.st_size)
                fp.unlink(missing_ok=True)
                bytes_freed += sz
                files_deleted += 1
            except OSError:
                pass

        # 3. Stock B-Roll cache & temp dirs
        for bdir in (
            settings.assets_dir / "broll",
            settings.assets_dir / "broll_videos",
            settings.storage_dir / "tmp",
            settings.storage_dir / "temp",
        ):
            for fp, st in list(_iter_files(bdir)):
                try:
                    sz = int(st.st_size)
                    fp.unlink(missing_ok=True)
                    bytes_freed += sz
                    files_deleted += 1
                except OSError:
                    pass
            _prune_empty_dirs(bdir)

        conn.commit()
    finally:
        conn.close()

    return {
        "ok": True,
        "action": "temp_orphans",
        "files_deleted": files_deleted,
        "bytes_freed": bytes_freed,
        "mb_freed": round(bytes_freed / 1048576.0, 1),
        "freed_fmt": _fmt_size(bytes_freed),
    }


def clean_playwright_caches(*, upload_worker_idle: bool) -> dict[str, Any]:
    """
    Safely clear ONLY Chromium disk caches (Cache, Code Cache, GPUCache, ShaderCache) inside Playwright
    profiles WITHOUT touching Cookies, Local Storage, IndexedDB, Extensions, or Login Sessions.
    Refuses if Upload Worker is active or skips any profile with an active browser lock.
    """
    if not upload_worker_idle:
        return {
            "ok": False,
            "action": "playwright_cache",
            "files_deleted": 0,
            "bytes_freed": 0,
            "mb_freed": 0.0,
            "freed_fmt": "0 B",
            "skipped_reason": "Upload Worker is currently active. Wait until upload finishes before clearing browser caches.",
        }

    bytes_freed = 0
    files_deleted = 0
    skipped_profiles: list[str] = []
    cleaned_profiles: list[str] = []

    if settings.profiles_dir.exists():
        for entry in sorted(settings.profiles_dir.iterdir(), key=lambda x: x.name.lower()):
            if not entry.is_dir() or entry.is_symlink():
                continue
            if _is_profile_locked(entry):
                skipped_profiles.append(entry.name)
                continue

            prof_freed = 0
            for rel_parts in SAFE_CHROMIUM_CACHE_RELPATHS:
                cdir = entry.joinpath(*rel_parts)
                if not cdir.exists() or not cdir.is_dir() or cdir.is_symlink():
                    continue
                # Paranoid guard: verify target stays strictly inside profiles_dir
                if not _is_within(cdir, settings.profiles_dir):
                    continue
                for fp, st in list(_iter_files(cdir)):
                    try:
                        sz = int(st.st_size)
                        fp.unlink(missing_ok=True)
                        bytes_freed += sz
                        prof_freed += sz
                        files_deleted += 1
                    except OSError:
                        continue
                _prune_empty_dirs(cdir)
            if prof_freed > 0:
                cleaned_profiles.append(entry.name)

    skipped_note = ""
    if skipped_profiles:
        skipped_note = f"Skipped open browser profile(s): {', '.join(skipped_profiles)}."

    return {
        "ok": True,
        "action": "playwright_cache",
        "files_deleted": files_deleted,
        "cleaned_profiles": cleaned_profiles,
        "skipped_profiles": skipped_profiles,
        "skipped_reason": skipped_note,
        "bytes_freed": bytes_freed,
        "mb_freed": round(bytes_freed / 1048576.0, 1),
        "freed_fmt": _fmt_size(bytes_freed),
    }


def delete_single_file(
    rel_path: str,
    *,
    render_worker_idle: bool,
    upload_worker_idle: bool,
) -> dict[str, Any]:
    """
    Safely delete a single non-protected file from the Largest Files table.
    Re-verifies allowed roots and live SQLite protection before unlinking.
    """
    raw_rel = str(rel_path or "").strip().replace("\\", "/")
    if not raw_rel or ".." in raw_rel.split("/"):
        return {"ok": False, "error": "Invalid file path.", "files_deleted": 0, "mb_freed": 0.0}

    target = (BASE_DIR / raw_rel).resolve()
    allowed_roots = (
        settings.raw_videos_dir,
        settings.rendered_clips_dir,
        settings.assets_dir / "broll",
        settings.assets_dir / "broll_videos",
        settings.storage_dir / "tmp",
        settings.storage_dir / "temp",
    )
    if not any(_is_within(target, r) for r in allowed_roots):
        return {"ok": False, "error": "Protected system/profile/database path cannot be deleted individually.", "files_deleted": 0, "mb_freed": 0.0}
    if _is_brand_asset_path(target):
        return {"ok": False, "error": "Campaign brand logo/assets are protected.", "files_deleted": 0, "mb_freed": 0.0}
    if not target.exists() or not target.is_file() or target.is_symlink():
        return {"ok": False, "error": "File no longer exists.", "files_deleted": 0, "mb_freed": 0.0}

    nk = _norm_key(target)
    conn = get_sync_db()
    try:
        maps = _load_db_maps(conn)
        if _is_within(target, settings.raw_videos_dir):
            if nk in maps["active_raw_paths"]:
                return {"ok": False, "error": "Protected: source video is needed by active or unrendered clips.", "files_deleted": 0, "mb_freed": 0.0}
            if not render_worker_idle and target.suffix.lower() in TEMP_EXTENSIONS:
                return {"ok": False, "error": "Render Worker is active; cannot delete partial download right now.", "files_deleted": 0, "mb_freed": 0.0}
            sz = target.stat().st_size
            target.unlink(missing_ok=True)
            sv = maps["sources_by_path"].get(nk)
            if sv:
                conn.execute(
                    "UPDATE source_videos SET local_path = '', file_cleaned = 1, status = CASE WHEN status = 'planned' THEN 'cleaned' ELSE status END WHERE id = ?",
                    (int(sv["id"]),),
                )
            conn.commit()
            _prune_empty_dirs(settings.raw_videos_dir, skip_brand_assets=True)
            return {
                "ok": True,
                "name": target.name,
                "files_deleted": 1,
                "bytes_freed": sz,
                "mb_freed": round(sz / 1048576.0, 1),
                "freed_fmt": _fmt_size(sz),
            }

        if _is_within(target, settings.rendered_clips_dir):
            if target.name.lower().endswith("_clean.mp4"):
                cid_str = target.stem.replace("clip_", "").replace("_clean", "")
                cid = int(cid_str) if cid_str.isdigit() else -1
                if cid in maps["active_review_clip_ids"]:
                    return {"ok": False, "error": "Protected: pre-burn cache belongs to a clip in Review/Saved Queue.", "files_deleted": 0, "mb_freed": 0.0}
                sz = target.stat().st_size
                target.unlink(missing_ok=True)
                if cid > 0:
                    conn.execute("UPDATE clips SET clean_path = '' WHERE id = ?", (cid,))
                conn.commit()
                return {
                    "ok": True,
                    "name": target.name,
                    "files_deleted": 1,
                    "bytes_freed": sz,
                    "mb_freed": round(sz / 1048576.0, 1),
                    "freed_fmt": _fmt_size(sz),
                }

            cl = maps["clips_by_rendered"].get(nk)
            if cl and str(cl["status"] or "").lower() in PROTECTED_CLIP_STATUSES:
                return {
                    "ok": False,
                    "error": f"Protected: Clip #{cl['id']} is {str(cl['status']).upper()}.",
                    "files_deleted": 0,
                    "mb_freed": 0.0,
                }
            if not cl and not render_worker_idle:
                return {"ok": False, "error": "Render Worker is active; wait until idle to delete orphaned clip.", "files_deleted": 0, "mb_freed": 0.0}

            sz = target.stat().st_size
            target.unlink(missing_ok=True)
            if cl:
                conn.execute("UPDATE clips SET rendered_path = '' WHERE id = ?", (int(cl["id"]),))
            conn.commit()
            return {
                "ok": True,
                "name": target.name,
                "files_deleted": 1,
                "bytes_freed": sz,
                "mb_freed": round(sz / 1048576.0, 1),
                "freed_fmt": _fmt_size(sz),
            }

        # Stock B-Roll / Temp folder file
        if not render_worker_idle:
            return {"ok": False, "error": "Render Worker is active; wait until idle to delete cache file.", "files_deleted": 0, "mb_freed": 0.0}
        sz = target.stat().st_size
        target.unlink(missing_ok=True)
        return {
            "ok": True,
            "name": target.name,
            "files_deleted": 1,
            "bytes_freed": sz,
            "mb_freed": round(sz / 1048576.0, 1),
            "freed_fmt": _fmt_size(sz),
        }
    finally:
        conn.close()


def run_idle_auto_cleanup(*, render_worker_idle: bool = True) -> dict[str, Any]:
    """
    Execute enabled automatic storage rules safely when Render Worker is idle:
      - Auto-clean completed raw sources (if enabled)
      - Auto-clean rejected/failed clips older than N days (if enabled)
      - Auto-clean uploaded/submitted clips older than N days (if enabled)
      - Always sweep stale pre-burn caches for already-finished clips
    """
    cfg = get_storage_settings()
    total_files = 0
    total_bytes = 0
    parts: list[str] = []

    if cfg["auto_clean_raw_sources"]:
        r_raw = clean_raw_sources(only_completed=True)
        if r_raw["bytes_freed"] > 0:
            total_files += r_raw["files_deleted"]
            total_bytes += r_raw["bytes_freed"]
            parts.append(f"{r_raw['files_deleted']} raw source(s)")

    if cfg["auto_clean_rejected_enabled"]:
        r_rej = clean_rejected_failed_clips(min_age_days=int(cfg["auto_clean_rejected_days"]))
        if r_rej["bytes_freed"] > 0:
            total_files += r_rej["files_deleted"]
            total_bytes += r_rej["bytes_freed"]
            parts.append(f"{r_rej['files_deleted']} rejected/failed clip(s)")

    if cfg["auto_clean_uploaded_enabled"]:
        r_up = clean_uploaded_clips(older_than_days=int(cfg["auto_clean_uploaded_days"]))
        if r_up["bytes_freed"] > 0:
            total_files += r_up["files_deleted"]
            total_bytes += r_up["bytes_freed"]
            parts.append(f"{r_up['files_deleted']} old uploaded clip(s)")

    return {
        "files_deleted": total_files,
        "bytes_freed": total_bytes,
        "mb_freed": round(total_bytes / 1048576.0, 1),
        "summary": ", ".join(parts),
    }
