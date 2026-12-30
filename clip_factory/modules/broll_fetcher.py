from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from config import settings


BROLL_CACHE_DIR = settings.assets_dir / "broll"
USER_AGENT = "ClipFactory/1.0 (Local Shorts Editor; https://localhost)"


def _slugify(query: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")[:48]
    digest = hashlib.md5(query.lower().encode("utf-8")).hexdigest()[:8]
    return f"{clean or 'broll'}_{digest}"


def fetch_broll_image(search_query: str, timeout_sec: float = 10.0) -> Path | None:
    """
    Fetch a clean, free-to-use contextual photo from Wikimedia Commons for a B-roll cutaway,
    caching locally in assets/broll/. Returns None on network failure (never crashes render).
    """
    query = (search_query or "").strip()
    if not query:
        return None

    BROLL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_path = BROLL_CACHE_DIR / f"{_slugify(query)}.jpg"
    if cached_path.exists() and cached_path.stat().st_size > 8_000:
        return cached_path

    headers = {"User-Agent": USER_AGENT}
    candidate_urls: list[str] = []

    try:
        with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=headers) as client:
            # 1. Openverse API (free, CC-licensed high-res photography, no API key required)
            try:
                ov = client.get(
                    "https://api.openverse.org/v1/images/",
                    params={"q": query, "page_size": 5, "mature": "false"},
                )
                if ov.status_code == 200:
                    for item in ov.json().get("results") or []:
                        u = item.get("url") or item.get("thumbnail")
                        if u and str(u).lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                            candidate_urls.append(str(u))
            except Exception:
                pass

            # 2. Wikimedia Commons fallback
            if not candidate_urls:
                try:
                    resp = client.get(
                        "https://commons.wikimedia.org/w/api.php",
                        params={
                            "action": "query",
                            "format": "json",
                            "generator": "search",
                            "gsrnamespace": 6,
                            "gsrsearch": query,
                            "gsrlimit": 8,
                            "prop": "imageinfo",
                            "iiprop": "url|size|mime",
                            "iiurlwidth": 1080,
                        },
                    )
                    if resp.status_code == 200:
                        pages = (resp.json().get("query") or {}).get("pages") or {}
                        for page in pages.values():
                            infos = page.get("imageinfo") or []
                            if not infos:
                                continue
                            info = infos[0]
                            mime = str(info.get("mime") or "").lower()
                            if mime not in ("image/jpeg", "image/png", "image/webp"):
                                continue
                            w = int(info.get("width") or 0)
                            h = int(info.get("height") or 0)
                            if w < 500 or h < 350:
                                continue
                            img_url = info.get("thumburl") or info.get("url")
                            if img_url:
                                candidate_urls.append(str(img_url))
                except Exception:
                    pass

            for url in candidate_urls[:4]:
                try:
                    img_resp = client.get(url)
                    if img_resp.status_code == 200 and len(img_resp.content) > 8_000:
                        arr = np.frombuffer(img_resp.content, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None and img.shape[0] >= 300 and img.shape[1] >= 400:
                            cv2.imwrite(str(cached_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                            return cached_path
                except Exception:
                    continue
    except Exception:
        return None
    return None


BROLL_VIDEO_DIR = settings.assets_dir / "broll_videos"

# Reject novelty, household product, meme, or ad stock results that break immersion
_BROLL_REJECT_TERMS = (
    "soap", "detergent", "shampoo", "bottle", "cosmetic", "packaging",
    "mockup", "meme", "cartoon", "comic", "clipart", "toy", "doll",
    "puppet", "funny-product", "advertisement", "commercial-product",
    "dish", "laundry", "cleaning-product", "perfume",
)


def _is_relevant_stock_video(vid: dict[str, Any], query: str) -> bool:
    """Filter out novelty/product/meme Pexels results and prefer genuine vertical HD clips."""
    slug = str(vid.get("url") or "").lower()
    tags = " ".join(str(t).lower() for t in (vid.get("tags") or []))
    meta = f"{slug} {tags}"
    q_low = (query or "").lower()
    for bad in _BROLL_REJECT_TERMS:
        if bad in meta and bad not in q_low:
            return False
    w = int(vid.get("width") or 0)
    h = int(vid.get("height") or 0)
    if w > 0 and h > 0 and h < w * 0.9:
        # Reject ultra-wide landscape videos when portrait orientation was requested
        return False
    return True


def fetch_broll_video(search_query: str, timeout_sec: float = 15.0) -> Path | None:
    """
    Fetch a short 0-copyright HD vertical stock video clip via Pexels Video API
    (ONLY when PEXELS_API_KEY is configured in .env), caching locally in assets/broll_videos/.
    Rejects novelty/product/meme results so stock B-roll stays grounded and high-quality.
    """
    api_key = (getattr(settings, "pexels_api_key", "") or "").strip()
    query = (search_query or "").strip()
    if not api_key or not query:
        return None
    BROLL_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    cached_mp4 = BROLL_VIDEO_DIR / f"{_slugify(query)}.mp4"
    if cached_mp4.exists() and cached_mp4.stat().st_size > 40_000:
        return cached_mp4
    try:
        with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers={"Authorization": api_key, "User-Agent": USER_AGENT}) as client:
            resp = client.get(
                "https://api.pexels.com/videos/search",
                params={"query": query, "per_page": 8, "orientation": "portrait"},
            )
            if resp.status_code != 200:
                return None
            for vid in resp.json().get("videos") or []:
                if not _is_relevant_stock_video(vid, query):
                    continue
                files = vid.get("video_files") or []
                # Pick a lightweight vertical HD MP4 (720p-1080p)
                mp4s = [
                    f for f in files
                    if str(f.get("file_type") or "").endswith("mp4")
                    and int(f.get("width") or 0) >= 540
                    and int(f.get("height") or 0) >= int(f.get("width") or 0)
                ]
                mp4s.sort(key=lambda f: abs(int(f.get("width") or 720) - 720))
                if not mp4s:
                    continue
                dl_url = str(mp4s[0].get("link") or "")
                if not dl_url:
                    continue
                vr = client.get(dl_url)
                if vr.status_code == 200 and len(vr.content) > 40_000:
                    cached_mp4.write_bytes(vr.content)
                    return cached_mp4
    except Exception:
        return None
    return None


def prepare_broll_overlays(broll_cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Download/load vertical HD moving stock video B-roll via Pexels Video API.
    When PEXELS_API_KEY is not configured, returns [] cleanly (NO random Openverse/Wikimedia photo fallback!).
    """
    api_key = (getattr(settings, "pexels_api_key", "") or "").strip()
    if not api_key:
        return []
    ready: list[dict[str, Any]] = []
    for cue in broll_cues or []:
        query = str(cue.get("search_query") or "").strip()
        if not query:
            continue
        at = max(0.5, float(cue.get("at_sec", 0.0)))
        dur = float(np.clip(float(cue.get("duration_sec", 2.5)), 1.5, 4.0))

        v_path = fetch_broll_video(query)
        if v_path is None:
            continue
        cap = cv2.VideoCapture(str(v_path))
        frames: list[np.ndarray] = []
        if cap.isOpened():
            while len(frames) < 96:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
        if len(frames) >= 12:
            ready.append({
                "at_sec": at,
                "end_sec": at + dur,
                "style": str(cue.get("style") or "fullscreen"),
                "image_bgr": frames[0],
                "video_frames": frames,
            })
    return ready


def fetch_logo_image(logo_domain: str, fallback_query: str = "", timeout_sec: float = 8.0) -> Path | None:
    """
    Fetch a crisp, square brand logo/icon for a tasteful pop-up badge (e.g. amazon.com -> Amazon logo).
    Caches locally in assets/broll/logo_<slug>.png.
    """
    domain = re.sub(r"^https?://", "", (logo_domain or "").strip().lower()).split("/")[0]
    BROLL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if domain:
        cached = BROLL_CACHE_DIR / f"logo_{_slugify(domain)}.png"
        if cached.exists() and cached.stat().st_size > 1_000:
            return cached
        urls = [
            f"https://www.google.com/s2/favicons?domain={domain}&sz=256",
            f"https://logo.clearbit.com/{domain}?size=256",
        ]
        headers = {"User-Agent": USER_AGENT}
        try:
            with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=headers) as client:
                for u in urls:
                    try:
                        resp = client.get(u)
                        if resp.status_code == 200 and len(resp.content) > 600:
                            arr = np.frombuffer(resp.content, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                            if img is not None and img.shape[0] >= 32 and img.shape[1] >= 32:
                                cv2.imwrite(str(cached), img)
                                return cached
                    except Exception:
                        continue
        except Exception:
            pass

    if fallback_query:
        return fetch_broll_image(fallback_query, timeout_sec=timeout_sec)
    return None


def prepare_popup_overlays(popup_cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Download/load brand logos or contextual icons for tasteful pop-up badges.
    Returns list of dicts: {at_sec, end_sec, label, icon_img}.
    """
    ready: list[dict[str, Any]] = []
    for cue in popup_cues or []:
        label = str(cue.get("label") or "").strip()[:28]
        domain = str(cue.get("logo_domain") or "").strip()
        query = str(cue.get("search_query") or label).strip()
        if not label and not domain:
            continue
        icon_path = fetch_logo_image(domain, fallback_query=query)
        icon_img = cv2.imread(str(icon_path), cv2.IMREAD_UNCHANGED) if icon_path else None
        at = max(0.3, float(cue.get("at_sec", 0.0)))
        dur = float(np.clip(float(cue.get("duration_sec", 2.2)), 1.4, 3.2))
        ready.append(
            {
                "at_sec": at,
                "end_sec": at + dur,
                "label": label or domain.split(".")[0].title(),
                "icon_img": icon_img,
            }
        )
    return ready
