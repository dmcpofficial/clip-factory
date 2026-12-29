from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

import gdown
import yt_dlp

from config import settings


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".m4v"}


class DownloadPausedError(Exception):
    """Raised when an active download is paused/aborted by the user."""


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Return duration, width, height, fps using ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.exists():
        return {"duration_sec": 0.0, "width": 0, "height": 0, "fps": 30.0}

    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {"duration_sec": 0.0, "width": 0, "height": 0, "fps": 30.0}

    data = json.loads(res.stdout)
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    width = 0
    height = 0
    fps = 30.0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width", 0) or 0)
            height = int(stream.get("height", 0) or 0)
            rate = stream.get("r_frame_rate", "30/1")
            if "/" in rate:
                num, den = rate.split("/", 1)
                if float(den) > 0:
                    fps = float(num) / float(den)
            break
    return {"duration_sec": duration, "width": width, "height": height, "fps": fps}


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")
    return cleaned[:80] or "video"


def extract_media_id(url: str) -> str | None:
    """Extract a canonical folder ID from a YouTube or Google Drive URL (e.g. yt_PG74X8-tydY)."""
    raw = (url or "").strip()
    if not raw:
        return None

    # YouTube patterns: watch?v=..., youtu.be/..., shorts/..., live/..., embed/...
    yt_match = re.search(
        r"(?:youtube\.com/(?:watch\?.*?v=|shorts/|live/|embed/)|youtu\.be/)([A-Za-z0-9_-]{11})",
        raw,
    )
    if yt_match:
        return f"yt_{yt_match.group(1)}"

    # Google Drive patterns: /file/d/<id>, /folders/<id>, id=<id>
    if "drive.google.com" in raw.lower():
        gd_match = re.search(r"/(?:file/d|folders)/([A-Za-z0-9_-]{10,})", raw) or re.search(
            r"[?&]id=([A-Za-z0-9_-]{10,})", raw
        )
        if gd_match:
            return f"gdrive_{gd_match.group(1)}"

    # Dropbox shared file/folder patterns
    if "dropbox.com" in raw.lower():
        import hashlib as _hl
        return f"dropbox_{_hl.md5(raw.split('&dl=')[0].encode('utf-8')).hexdigest()[:12]}"

    return None


def find_cached_media(url: str) -> Path | None:
    """Check if a completed video for this URL's media ID already exists in raw_videos/."""
    media_id = extract_media_id(url)
    if not media_id or not settings.raw_videos_dir.exists():
        return None

    # 1. Check canonical ID-named folder: storage/raw_videos/<media_id>/
    id_dir = settings.raw_videos_dir / media_id
    if id_dir.is_dir():
        candidates = [
            p for p in id_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and p.stat().st_size > 10_000
        ]
        if candidates:
            return max(candidates, key=lambda p: p.stat().st_size)

    # 2. Backward-compatible scan: check legacy src_* folders for a file matching the raw ID
    raw_id = media_id.split("_", 1)[1] if "_" in media_id else media_id
    for p in settings.raw_videos_dir.rglob("*"):
        if (
            p.is_file()
            and p.suffix.lower() in VIDEO_EXTENSIONS
            and p.stat().st_size > 10_000
            and p.stem == raw_id
        ):
            return p

    return None


def download_source_media(
    url: str,
    source_video_id: int,
    should_abort: Callable[[], bool] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Download a source video into an ID-named folder (or reuse if already downloaded)."""
    settings.ensure_directories()

    cached = find_cached_media(url)
    if cached:
        if on_progress:
            on_progress(100.0, f"Reusing cached {cached.name}")
        meta = probe_video_metadata(cached)
        return {
            "local_path": str(cached),
            "title": cached.stem,
            "duration_sec": meta["duration_sec"],
            "width": meta["width"],
            "height": meta["height"],
            "reused": True,
        }

    if should_abort and should_abort():
        raise DownloadPausedError("Download paused before start")

    media_id = extract_media_id(url)
    folder_name = media_id if media_id else f"src_{source_video_id}"
    target_dir = settings.raw_videos_dir / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    if "drive.google.com" in url.lower():
        if on_progress:
            on_progress(1.0, "Connecting to Google Drive...")
        downloaded_path = _download_gdrive(url, target_dir, should_abort=should_abort, on_progress=on_progress)
        title = downloaded_path.stem
    elif "dropbox.com" in url.lower():
        if on_progress:
            on_progress(1.0, "Connecting to Dropbox...")
        downloaded_path = _download_dropbox(url, target_dir, should_abort=should_abort, on_progress=on_progress)
        title = downloaded_path.stem
    else:
        downloaded_path, title = _download_ytdlp(
            url, target_dir, should_abort=should_abort, on_progress=on_progress
        )

    if on_progress:
        on_progress(100.0, "Download complete")

    meta = probe_video_metadata(downloaded_path)
    return {
        "local_path": str(downloaded_path),
        "title": title,
        "duration_sec": meta["duration_sec"],
        "width": meta["width"],
        "height": meta["height"],
        "reused": False,
    }


def _download_gdrive(
    url: str,
    target_dir: Path,
    should_abort: Callable[[], bool] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    if "/folders/" in url:
        files = gdown.download_folder(
            url=url,
            output=str(target_dir),
            quiet=False,
            use_cookies=False,
            remaining_ok=True,
        )
        candidates = [Path(f) for f in (files or []) if Path(f).suffix.lower() in VIDEO_EXTENSIONS]
        if not candidates:
            candidates = [p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
        if not candidates:
            raise FileNotFoundError(f"No video files found in Google Drive folder: {url}")
        return max(candidates, key=lambda p: p.stat().st_size)

    # Extract canonical Drive file ID (works cleanly with gdown 7.x which removed fuzzy=True)
    m_id = re.search(r"/file/d/([A-Za-z0-9_-]{10,})", url) or re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", url)
    file_id = m_id.group(1) if m_id else None

    output_path = target_dir / f"{file_id or 'gdrive_source'}.mp4"
    cancel_evt = None
    if should_abort:
        import threading
        cancel_evt = threading.Event()

    def _gd_progress(downloaded: int, total: int | None) -> None:
        if should_abort and should_abort():
            if cancel_evt is not None:
                cancel_evt.set()
            raise DownloadPausedError("Google Drive download paused by user")
        if on_progress:
            if total and total > 0:
                pct = min(99.0, (downloaded / total) * 100.0)
                on_progress(pct, f"Google Drive: {downloaded / 1048576:.1f} / {total / 1048576:.1f} MB")
            else:
                on_progress(15.0, f"Google Drive: {downloaded / 1048576:.1f} MB downloaded...")

    kwargs: dict[str, Any] = {
        "output": str(output_path),
        "quiet": False,
        "resume": True,
        "progress": _gd_progress,
    }
    if cancel_evt is not None:
        kwargs["cancel"] = cancel_evt
    if file_id:
        kwargs["id"] = file_id
    else:
        kwargs["url"] = url

    result = gdown.download(**kwargs)
    if should_abort and should_abort():
        raise DownloadPausedError("Google Drive download paused by user")
    if not result:
        raise RuntimeError(f"gdown failed to download: {url}")
    return Path(str(result))


def _download_dropbox(
    url: str,
    target_dir: Path,
    should_abort: Callable[[], bool] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Download a Dropbox shared file or folder (?dl=1), auto-extracting ZIP folders."""
    import zipfile
    import httpx

    dl_url = re.sub(r"([?&])dl=0\b", r"\1dl=1", url)
    if "dl=1" not in dl_url:
        dl_url = f"{dl_url}{'&' if '?' in dl_url else '?'}dl=1"

    temp_file = target_dir / "dropbox_download.bin"
    downloaded = 0
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        with client.stream("GET", dl_url) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            ctype = (resp.headers.get("content-type") or "").lower()
            cdisp = resp.headers.get("content-disposition") or ""
            is_zip = ("zip" in ctype) or (".zip" in cdisp.lower()) or ("/scl/fo/" in url.lower())
            with temp_file.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=262144):
                    if should_abort and should_abort():
                        raise DownloadPausedError("Dropbox download paused by user")
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if on_progress:
                        if total > 0:
                            pct = min(95.0, (downloaded / total) * 95.0)
                            on_progress(pct, f"Dropbox: {downloaded / 1048576:.1f} / {total / 1048576:.1f} MB")
                        else:
                            on_progress(25.0, f"Dropbox: {downloaded / 1048576:.1f} MB downloaded...")

    if is_zip or zipfile.is_zipfile(temp_file):
        if on_progress:
            on_progress(96.0, "Extracting Dropbox folder archive...")
        with zipfile.ZipFile(temp_file, "r") as zf:
            zf.extractall(target_dir)
        temp_file.unlink(missing_ok=True)
        candidates = [p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
        if not candidates:
            raise FileNotFoundError(f"No video files found inside Dropbox folder: {url}")
        return max(candidates, key=lambda p: p.stat().st_size)

    final_mp4 = target_dir / "dropbox_source.mp4"
    temp_file.replace(final_mp4)
    return final_mp4


def _download_ytdlp(
    url: str,
    target_dir: Path,
    should_abort: Callable[[], bool] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[Path, str]:
    outtmpl = str(target_dir / "%(id)s.%(ext)s")

    def _progress_hook(d: dict[str, Any]) -> None:
        if should_abort and should_abort():
            raise DownloadPausedError("Download paused by user")
        if not on_progress:
            return
        status = d.get("status")
        if status == "downloading":
            downloaded = float(d.get("downloaded_bytes") or 0.0)
            total = float(d.get("total_bytes") or d.get("total_bytes_estimate") or 0.0)
            pct = (downloaded / total * 100.0) if total > 0 else 0.0
            speed = float(d.get("speed") or 0.0)
            eta = d.get("eta")
            parts = []
            if total > 0:
                parts.append(f"{downloaded / 1048576:.1f} / {total / 1048576:.1f} MB")
            elif downloaded > 0:
                parts.append(f"{downloaded / 1048576:.1f} MB")
            if speed > 0:
                if speed >= 1048576:
                    parts.append(f"{speed / 1048576:.1f} MB/s")
                else:
                    parts.append(f"{speed / 1024:.0f} KB/s")
            if eta is not None and isinstance(eta, (int, float)) and eta >= 0:
                mins, secs = divmod(int(eta), 60)
                parts.append(f"ETA {mins}m {secs:02d}s" if mins else f"ETA {secs}s")
            on_progress(min(99.0, pct), " • ".join(parts) or "Downloading...")
        elif status == "finished":
            on_progress(99.0, "Merging video & audio...")

    base_opts: dict[str, Any] = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "concurrent_fragment_downloads": 4,
        "progress_hooks": [_progress_hook],
    }

    attempts = [
        base_opts,
        {
            **base_opts,
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
            "concurrent_fragment_downloads": 1,
        },
    ]

    last_exc: Exception | None = None
    title = "source_video"
    for idx, ydl_opts in enumerate(attempts):
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                title = str(info.get("title") or info.get("id") or "source_video")
                filename = Path(ydl.prepare_filename(info))
                mp4_candidate = filename.with_suffix(".mp4")
                if mp4_candidate.exists():
                    return mp4_candidate, title
                if filename.exists():
                    return filename, title
            break
        except DownloadPausedError:
            raise
        except Exception as exc:
            last_exc = exc
            if idx == 0 and "403" in str(exc):
                if on_progress:
                    on_progress(1.0, "YouTube 403 — retrying with mobile client...")
                continue
            raise
    else:
        if last_exc:
            raise last_exc

    candidates = [p for p in target_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS]
    if not candidates:
        raise FileNotFoundError(f"yt-dlp completed but no video found in {target_dir}")
    return max(candidates, key=lambda p: p.stat().st_size), _sanitize_filename(title)


def cleanup_raw_video(local_path: str) -> bool:
    """Delete a downloaded raw video and its parent src_<id> directory to reclaim disk space."""
    if not local_path:
        return False
    p = Path(local_path)
    try:
        if p.exists():
            p.unlink()
        parent = p.parent
        if parent.exists() and parent.parent == settings.raw_videos_dir:
            shutil.rmtree(parent, ignore_errors=True)
        return True
    except Exception:
        return False
