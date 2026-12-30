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


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
LOGO_KEYWORDS = ("logo", "watermark", "brand", "wm", "overlay", "badge", "icon", "bug", "stamp", "transparent", "mark")


def _brand_assets_dir(campaign_id: int) -> Path:
    return settings.raw_videos_dir / f"brand_camp_{int(campaign_id)}"


def find_campaign_folder_assets(
    source_video_path: str | Path | None = None,
    campaign_id: int | None = None,
) -> dict[str, Any]:
    """
    Locate any campaign logos/watermarks (logos/) and photos (photos/) downloaded alongside a source video
    (e.g. Google Drive/Dropbox Content Vault) OR inside the dedicated campaign brand assets folder.
    """
    result: dict[str, Any] = {"logo_path": None, "logo_paths": [], "photo_paths": []}
    search_roots: list[Path] = []
    if source_video_path:
        try:
            parent = Path(source_video_path).parent
            if parent.is_dir():
                search_roots.append(parent)
        except Exception:
            pass
    if campaign_id is not None:
        bdir = _brand_assets_dir(campaign_id)
        if bdir.is_dir() and bdir not in search_roots:
            search_roots.append(bdir)

    seen_logos: list[Path] = []
    seen_photos: list[Path] = []
    for root in search_roots:
        try:
            logos_dir = root / "logos"
            if logos_dir.is_dir():
                for p in sorted(
                    [x for x in logos_dir.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS and x.stat().st_size > 500],
                    key=lambda x: (0 if x.suffix.lower() == ".png" else 1, x.name.lower()),
                ):
                    if p not in seen_logos:
                        seen_logos.append(p)
            photos_dir = root / "photos"
            if photos_dir.is_dir():
                for p in sorted(
                    [x for x in photos_dir.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS and x.stat().st_size > 1000],
                    key=lambda x: x.name.lower(),
                ):
                    if p not in seen_photos:
                        seen_photos.append(p)
        except Exception:
            pass

    if seen_logos:
        result["logo_path"] = str(seen_logos[0])
        result["logo_paths"] = [str(p) for p in seen_logos[:6]]
    if seen_photos:
        result["photo_paths"] = [str(p) for p in seen_photos[:8]]
    return result


def download_brand_assets(urls: list[str], campaign_id: int) -> dict[str, Any]:
    """
    Download logos, watermarks, and brand photos from Google Drive folders/files, Dropbox links,
    or direct image URLs into storage/raw_videos/brand_camp_<campaign_id>/{logos,photos}/.
    """
    settings.ensure_directories()
    root = _brand_assets_dir(campaign_id)
    logos_dir = root / "logos"
    photos_dir = root / "photos"
    logos_dir.mkdir(parents=True, exist_ok=True)
    photos_dir.mkdir(parents=True, exist_ok=True)

    for raw_url in urls or []:
        url = (raw_url or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        ul = url.lower()
        try:
            if "drive.google.com" in ul and "/folders/" in ul:
                entries = gdown.download_folder(
                    url=url,
                    output=str(root),
                    skip_download=True,
                    quiet=True,
                    use_cookies=False,
                )
                img_entries = [
                    e for e in (entries or [])
                    if Path(str(getattr(e, "path", "") or getattr(e, "local_path", ""))).suffix.lower() in IMAGE_EXTENSIONS
                ]
                has_videos = any(
                    Path(str(getattr(e, "path", "") or getattr(e, "local_path", ""))).suffix.lower() in VIDEO_EXTENSIONS
                    for e in (entries or [])
                )
                for ie in img_entries[:10]:
                    ie_id = str(getattr(ie, "id", "") or "").strip()
                    ie_rel = str(getattr(ie, "path", "") or getattr(ie, "local_path", ""))
                    ie_p = Path(ie_rel)
                    if not ie_id:
                        continue
                    is_logo = any(k in ie_rel.lower() for k in LOGO_KEYWORDS) or (
                        not has_videos and ie_p.suffix.lower() in (".png", ".webp")
                    )
                    dest_dir = logos_dir if is_logo else photos_dir
                    dest = dest_dir / (_sanitize_filename(ie_p.stem) + ie_p.suffix.lower())
                    if not dest.exists():
                        gdown.download(id=ie_id, output=str(dest), quiet=True, resume=True)
            elif "drive.google.com" in ul:
                m_id = re.search(r"/file/d/([A-Za-z0-9_-]{10,})", url) or re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", url)
                if m_id:
                    dest = logos_dir / f"logo_{m_id.group(1)}.png"
                    if not dest.exists():
                        gdown.download(id=m_id.group(1), output=str(dest), quiet=True, resume=True)
            elif "dropbox.com" in ul:
                import zipfile
                import httpx

                dl_url = re.sub(r"([?&])dl=0\b", r"\1dl=1", url)
                if "dl=1" not in dl_url:
                    dl_url = f"{dl_url}{'&' if '?' in dl_url else '?'}dl=1"
                tmp = root / "brand_dropbox.bin"
                with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                    resp = client.get(dl_url)
                    resp.raise_for_status()
                    tmp.write_bytes(resp.content)
                if zipfile.is_zipfile(tmp):
                    extract_dir = root / "_extracted"
                    with zipfile.ZipFile(tmp, "r") as zf:
                        zf.extractall(extract_dir)
                    tmp.unlink(missing_ok=True)
                    for img in extract_dir.rglob("*"):
                        if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS and img.stat().st_size > 500:
                            is_logo = any(k in str(img).lower() for k in LOGO_KEYWORDS) or img.suffix.lower() == ".png"
                            dest_dir = logos_dir if is_logo else photos_dir
                            dest = dest_dir / (_sanitize_filename(img.stem) + img.suffix.lower())
                            if not dest.exists():
                                shutil.copy2(img, dest)
                    shutil.rmtree(extract_dir, ignore_errors=True)
                else:
                    dest = logos_dir / "dropbox_logo.png"
                    tmp.replace(dest)
            elif re.search(r"\.(png|webp|jpg|jpeg)(\?|$)", ul):
                import httpx

                ext = "." + re.search(r"\.(png|webp|jpg|jpeg)(\?|$)", ul).group(1).lower()
                fname = _sanitize_filename(Path(url.split("?")[0]).stem) + ext
                dest = logos_dir / fname
                if not dest.exists():
                    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                        resp = client.get(url, headers={"User-Agent": "Mozilla/5.0 ClipFactory/1.0"})
                        resp.raise_for_status()
                        dest.write_bytes(resp.content)
        except Exception:
            continue

    return find_campaign_folder_assets(None, campaign_id=campaign_id)


class DownloadPausedError(Exception):
    """Raised when an active download is paused/aborted by the user."""


class BrandAssetsOnlyError(Exception):
    """Raised when a queued Drive/Dropbox link contains only logos/photos (0 videos) and was auto-saved as brand assets."""

    def __init__(self, message: str, logo_count: int = 0, photo_count: int = 0) -> None:
        super().__init__(message)
        self.logo_count = logo_count
        self.photo_count = photo_count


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
    """Check if `url` is a local video file path OR already exists in raw_videos/."""
    raw = (url or "").strip().strip('"').strip("'")
    if raw and not raw.lower().startswith(("http://", "https://")):
        local_p = Path(raw)
        if local_p.is_file() and local_p.suffix.lower() in VIDEO_EXTENSIONS and local_p.stat().st_size > 10_000:
            return local_p

    media_id = extract_media_id(raw)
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
    campaign_id: int | None = None,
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
        downloaded_path = _download_gdrive(
            url, target_dir, should_abort=should_abort, on_progress=on_progress, campaign_id=campaign_id
        )
        title = downloaded_path.stem
    elif "dropbox.com" in url.lower():
        if on_progress:
            on_progress(1.0, "Connecting to Dropbox...")
        downloaded_path = _download_dropbox(
            url, target_dir, should_abort=should_abort, on_progress=on_progress, campaign_id=campaign_id
        )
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
    campaign_id: int | None = None,
) -> Path:
    file_id: str | None = None
    preferred_name: str | None = None

    if "/folders/" in url:
        if on_progress:
            on_progress(1.0, "Scanning Google Drive folder & subfolders...")
        # gdown 7.x removed remaining_ok; use skip_download=True to list nested subfolders first
        # and download ONLY the video file with live progress + Pause/Cancel support!
        entries = gdown.download_folder(
            url=url,
            output=str(target_dir),
            skip_download=True,
            quiet=True,
            use_cookies=False,
        )
        video_entries = [
            e for e in (entries or [])
            if Path(str(getattr(e, "path", "") or getattr(e, "local_path", ""))).suffix.lower() in VIDEO_EXTENSIONS
        ]
        image_entries = [
            e for e in (entries or [])
            if Path(str(getattr(e, "path", "") or getattr(e, "local_path", ""))).suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not video_entries:
            if image_entries and campaign_id is not None:
                if on_progress:
                    on_progress(50.0, f"Detected {len(image_entries)} logo/image file(s) (0 videos) â€” saving as Brand Assets...")
                saved = download_brand_assets([url], campaign_id=campaign_id)
                n_logos = len(saved.get("logo_paths") or [])
                n_photos = len(saved.get("photo_paths") or [])
                raise BrandAssetsOnlyError(
                    f"Auto-routed logo/image Drive folder to Brand Assets ({n_logos} logo(s), {n_photos} photo(s)).",
                    logo_count=n_logos,
                    photo_count=n_photos,
                )
            raise FileNotFoundError(f"No video files found inside Google Drive folder (checked all subfolders): {url}")

        # Prefer full/raw/video/episode subfolders over sample/example folders if multiple videos exist
        def _rank_entry(e) -> tuple[int, int]:
            rel = str(getattr(e, "path", "")).lower()
            is_sample = any(k in rel for k in ("sample", "example", "demo"))
            is_full = any(k in rel for k in ("full", "raw", "episode", "footage", "video", "main"))
            return (0 if is_sample else 1, 1 if is_full else 0)

        video_entries.sort(key=_rank_entry, reverse=True)
        chosen = video_entries[0]
        file_id = str(getattr(chosen, "id", "") or "").strip() or None
        rel_path = Path(str(getattr(chosen, "path", "") or "gdrive_video.mp4"))
        preferred_name = _sanitize_filename(rel_path.stem) + rel_path.suffix.lower()

        # Also download any brand logos (logos/) and campaign photos (photos/) from the Drive folder!
        image_entries = [
            e for e in (entries or [])
            if Path(str(getattr(e, "path", "") or getattr(e, "local_path", ""))).suffix.lower() in IMAGE_EXTENSIONS
        ]
        if image_entries:
            logos_dir = target_dir / "logos"
            photos_dir = target_dir / "photos"
            logo_count = 0
            photo_count = 0
            for ie in image_entries:
                if should_abort and should_abort():
                    raise DownloadPausedError("Google Drive asset download paused by user")
                ie_id = str(getattr(ie, "id", "") or "").strip()
                ie_rel = str(getattr(ie, "path", "") or getattr(ie, "local_path", ""))
                ie_p = Path(ie_rel)
                if not ie_id:
                    continue
                is_logo = any(k in ie_rel.lower() for k in LOGO_KEYWORDS)
                if is_logo and logo_count < 3:
                    logos_dir.mkdir(parents=True, exist_ok=True)
                    dest = logos_dir / (_sanitize_filename(ie_p.stem) + ie_p.suffix.lower())
                    if not dest.exists():
                        try:
                            gdown.download(id=ie_id, output=str(dest), quiet=True, resume=True)
                        except Exception:
                            pass
                    if dest.exists():
                        logo_count += 1
                elif not is_logo and photo_count < 6:
                    photos_dir.mkdir(parents=True, exist_ok=True)
                    dest = photos_dir / (_sanitize_filename(ie_p.stem) + ie_p.suffix.lower())
                    if not dest.exists():
                        try:
                            gdown.download(id=ie_id, output=str(dest), quiet=True, resume=True)
                        except Exception:
                            pass
                    if dest.exists():
                        photo_count += 1

        if on_progress:
            on_progress(3.0, f"Found {rel_path.name} in Drive folder â€” starting download...")
    else:
        # Extract canonical Drive file ID (works cleanly with gdown 7.x which removed fuzzy=True)
        m_id = re.search(r"/file/d/([A-Za-z0-9_-]{10,})", url) or re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", url)
        file_id = m_id.group(1) if m_id else None

    output_path = target_dir / (preferred_name or f"{file_id or 'gdrive_source'}.mp4")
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
    campaign_id: int | None = None,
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
        # Also organize any logos/watermarks/photos extracted from the Dropbox vault
        logos_dir = target_dir / "logos"
        photos_dir = target_dir / "photos"
        for img in target_dir.rglob("*"):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS and img.stat().st_size > 500:
                if img.parent in (logos_dir, photos_dir):
                    continue
                is_logo = any(k in str(img).lower() for k in LOGO_KEYWORDS)
                dest_dir = logos_dir if is_logo else photos_dir
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / (_sanitize_filename(img.stem) + img.suffix.lower())
                if not dest.exists():
                    try:
                        shutil.copy2(img, dest)
                    except Exception:
                        pass
        candidates = [p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
        if not candidates:
            extracted_imgs = [p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if extracted_imgs and campaign_id is not None:
                broot = _brand_assets_dir(campaign_id)
                (broot / "logos").mkdir(parents=True, exist_ok=True)
                (broot / "photos").mkdir(parents=True, exist_ok=True)
                n_l, n_p = 0, 0
                for img in extracted_imgs[:12]:
                    is_l = any(k in str(img).lower() for k in LOGO_KEYWORDS) or img.suffix.lower() == ".png"
                    dest = (broot / ("logos" if is_l else "photos")) / (_sanitize_filename(img.stem) + img.suffix.lower())
                    if not dest.exists():
                        shutil.copy2(img, dest)
                    if is_l:
                        n_l += 1
                    else:
                        n_p += 1
                raise BrandAssetsOnlyError(
                    f"Auto-routed logo/image Dropbox folder to Brand Assets ({n_l} logo(s), {n_p} photo(s)).",
                    logo_count=n_l,
                    photo_count=n_p,
                )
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
            on_progress(min(99.0, pct), " â€¢ ".join(parts) or "Downloading...")
        elif status == "finished":
            on_progress(99.0, "Merging video & audio...")

    base_opts: dict[str, Any] = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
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
            
            "concurrent_fragment_downloads": 1,
        },
    ]

    last_exc: Exception | None = None
    title = "source_video"
    for idx, ydl_opts in enumerate(attempts):
        try:
            if on_progress:
                on_progress(1.0, "Fetching YouTube formats & metadata...")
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
                    on_progress(1.0, "YouTube 403 â€” retrying with mobile client...")
                continue
            raise
    else:
        if last_exc:
            raise last_exc


def download_clip_slice(
    url: str,
    clip_id: int,
    start_sec: float,
    end_sec: float,
    on_progress: Callable[[float, str], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> tuple[Path, float]:
    """
    Download ONLY the exact [start_sec - 2s, end_sec + 2s] slice of a YouTube/web video
    via yt-dlp download_ranges (takes ~3-5s and ~15 MB instead of re-downloading a 2-hour video!).
    Returns (slice_mp4_path, slice_offset_sec).
    """
    import yt_dlp
    from yt_dlp.utils import download_range_func

    settings.ensure_directories()
    slice_start = max(0.0, float(start_sec) - 2.0)
    slice_end = float(end_sec) + 2.5
    out_base = settings.raw_videos_dir / f"slice_clip_{clip_id}"
    for stale in settings.raw_videos_dir.glob(f"slice_clip_{clip_id}.*"):
        stale.unlink(missing_ok=True)

    def _progress_hook(d: dict[str, Any]) -> None:
        if should_abort and should_abort():
            raise DownloadPausedError("Slice download aborted")
        if on_progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            pct = (downloaded / total * 100.0) if total > 0 else 50.0
            on_progress(min(99.0, pct), f"Downloading clip slice ({downloaded / 1048576:.1f} MB)...")

    ydl_opts: dict[str, Any] = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(out_base) + ".%(ext)s",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 4,
        "fragment_retries": 4,
        "download_ranges": download_range_func(None, [(slice_start, slice_end)]),
        "force_keyframes_at_cuts": True,
        "progress_hooks": [_progress_hook],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = Path(ydl.prepare_filename(info))
        mp4_candidate = filename.with_suffix(".mp4")
        if mp4_candidate.exists() and mp4_candidate.stat().st_size > 10_000:
            return mp4_candidate, slice_start
        if filename.exists() and filename.stat().st_size > 10_000:
            return filename, slice_start

    for cand in settings.raw_videos_dir.glob(f"slice_clip_{clip_id}.*"):
        if cand.stat().st_size > 10_000:
            return cand, slice_start
    raise RuntimeError(f"Failed to download clip slice for clip #{clip_id}")


def probe_url_download_size(raw_input: str) -> dict[str, Any]:
    """
    Fast metadata-only preflight check (download=False) for Quick Clip confirmation:
    Returns title, duration_sec, estimated download size in MB, and whether a local video
    or saved transcript already exists (so the user knows before downloading!).
    """
    u = (raw_input or "").strip().strip('"').strip("'")
    if not u:
        return {"url": "", "error": "Empty URL"}

    # Local file path
    local_p = Path(u)
    if local_p.exists() and local_p.is_file():
        size_mb = round(local_p.stat().st_size / (1024 * 1024), 1)
        dur = 0.0
        try:
            dur = float(probe_video_metadata(local_p).get("duration_sec") or 0.0)
        except Exception:
            pass
        return {
            "url": u,
            "title": local_p.name,
            "duration_sec": round(dur, 1),
            "size_mb": size_mb,
            "download_mb": 0.0,
            "is_local": True,
            "has_cached_video": True,
            "has_cached_transcript": False,
            "error": "",
        }

    # Check local cache & saved media_id transcript first
    cached_vid = find_cached_media(u)
    mid = extract_media_id(u) or ""
    mid_safe = "".join(c for c in mid if c.isalnum() or c in ("_", "-"))[:64] if mid else ""
    has_tr = bool(mid_safe and (settings.transcripts_dir / f"{mid_safe}.json").exists())

    import yt_dlp

    ydl_opts: dict[str, Any] = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "socket_timeout": 12,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(u, download=False)
        title = str(info.get("title") or info.get("id") or u)
        dur = float(info.get("duration") or 0.0)
        total_bytes = 0
        req_fmts = info.get("requested_formats") or []
        if req_fmts:
            for rf in req_fmts:
                b = rf.get("filesize") or rf.get("filesize_approx") or 0
                if not b and rf.get("tbr") and dur > 0:
                    b = int(float(rf["tbr"]) * 1000.0 / 8.0 * dur)
                total_bytes += int(b or 0)
        else:
            b = info.get("filesize") or info.get("filesize_approx") or 0
            if not b and info.get("tbr") and dur > 0:
                b = int(float(info["tbr"]) * 1000.0 / 8.0 * dur)
            total_bytes = int(b or 0)
        size_mb = round(total_bytes / (1024 * 1024), 1) if total_bytes > 0 else None
        download_mb = 0.0 if (cached_vid or has_tr) else size_mb
        return {
            "url": u,
            "title": title,
            "duration_sec": round(dur, 1),
            "size_mb": size_mb,
            "download_mb": download_mb,
            "is_local": False,
            "has_cached_video": bool(cached_vid),
            "has_cached_transcript": has_tr,
            "error": "",
        }
    except Exception as exc:
        return {
            "url": u,
            "title": u,
            "duration_sec": 0.0,
            "size_mb": None,
            "download_mb": None,
            "is_local": False,
            "has_cached_video": bool(cached_vid),
            "has_cached_transcript": has_tr,
            "error": str(exc)[:180],
        }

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
