from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from config import detect_video_encoder, settings
from modules.broll_fetcher import prepare_broll_overlays, prepare_popup_overlays
from modules.channel_presets import get_channel_preset
from modules.depth_layer import (
    composite_depth_frame,
    prepare_validated_depth_beats,
    resolve_depth_beats_for_clip,
)
from modules.downloader import find_campaign_folder_assets
from modules.growth_presets import resolve_mode_profile, resolve_mood_profile, resolve_preset_profile
from modules.speaker_tracker import ActiveSpeakerTracker, evaluate_zoom_factor
from modules.subtitle_builder import _remap_time, build_animated_ass, extract_caption_emoji_cues


class RenderAbortedError(Exception):
    """Raised when an active FFmpeg render is paused or deleted by the user."""


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a Windows or POSIX path for FFmpeg's ass/subtitles filter."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", r"\:")
    s = s.replace("'", r"\'")
    return s


def _hex_to_bgr_tuple(hex_color: str | None, fallback: tuple[int, int, int] = (35, 210, 255)) -> tuple[int, int, int]:
    h = (hex_color or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return (b, g, r)
        except ValueError:
            pass
    return fallback


def _pick_music_track(mood: str, channel_preset: str | None = None) -> Path | None:
    """
    Pick a niche-matched background music track:
      1. First checks `assets/music/<channel_preset>/` when a Channel Growth preset is active.
      2. Falls back to `assets/music/` matching `mood`.
    """
    if mood == "none" or not settings.music_dir.exists():
        return None
    exts = (".wav", ".mp3", ".m4a", ".ogg")
    if channel_preset:
        sub = settings.music_dir / str(channel_preset).strip().lower()
        if sub.is_dir():
            sub_cands = [p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in exts]
            if sub_cands:
                sub_matches = [p for p in sub_cands if mood.lower() in p.stem.lower()]
                return random.choice(sub_matches) if sub_matches else random.choice(sub_cands)

    candidates = [
        p
        for p in settings.music_dir.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    ]
    if not candidates:
        return None
    mood_matches = [p for p in candidates if mood.lower() in p.stem.lower()]
    return random.choice(mood_matches) if mood_matches else random.choice(candidates)


def _crop_frame_9_16(
    frame,
    center_x: float,
    center_y: float,
    zoom: float,
    out_w: int,
    out_h: int,
):
    src_h, src_w = frame.shape[:2]
    target_aspect = out_w / out_h  # 9/16 = 0.5625

    base_crop_h = src_h
    base_crop_w = int(round(base_crop_h * target_aspect))
    if base_crop_w > src_w:
        base_crop_w = src_w
        base_crop_h = int(round(base_crop_w / target_aspect))

    crop_w = max(64, int(round(base_crop_w / max(1.0, zoom))))
    crop_h = max(64, int(round(base_crop_h / max(1.0, zoom))))

    cx_px = int(round(center_x * src_w))
    cy_px = int(round(center_y * src_h))

    x1 = max(0, min(src_w - crop_w, cx_px - crop_w // 2))
    y1 = max(0, min(src_h - crop_h, cy_px - crop_h // 2))
    cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
    return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def _crop_frame_split_9_16(
    frame: np.ndarray,
    top_x: float,
    top_y: float,
    bot_x: float,
    bot_y: float,
    zoom: float,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """
    Render a parallel stacked 2-speaker split-screen (Top = Left Speaker, Bottom = Right Speaker).
    Strictly partitions the source frame at the midpoint between the two speakers so the same
    person can NEVER appear in both top and bottom panels.
    """
    src_h, src_w = frame.shape[:2]
    divider_h = 4
    panel_h = (out_h - divider_h) // 2
    panel_bot_h = out_h - divider_h - panel_h

    # Ensure top is strictly left speaker and bottom is strictly right speaker
    lx, ly, rx, ry = (top_x, top_y, bot_x, bot_y) if top_x <= bot_x else (bot_x, bot_y, top_x, top_y)
    mid_px = int(np.clip(round(((lx + rx) * 0.5) * src_w), int(src_w * 0.35), int(src_w * 0.65)))

    left_half = frame[:, :mid_px]
    right_half = frame[:, mid_px:]

    # Convert speaker centers into each isolated half's local normalized coordinates
    left_local_x = float(np.clip((lx * src_w) / max(1, left_half.shape[1]), 0.15, 0.85))
    right_local_x = float(np.clip(((rx * src_w) - mid_px) / max(1, right_half.shape[1]), 0.15, 0.85))

    top_panel = _crop_frame_9_16(left_half, left_local_x, ly, 1.0, out_w, panel_h)
    bot_panel = _crop_frame_9_16(right_half, right_local_x, ry, 1.0, out_w, panel_bot_h)
    divider = np.full((divider_h, out_w, 3), 24, dtype=np.uint8)
    return np.vstack([top_panel, divider, bot_panel])


def _crop_frame_letterbox_black(
    frame: np.ndarray,
    center_x: float,
    center_y: float,
    zoom: float,
    out_w: int,
    out_h: int,
    *,
    square: bool = True,
) -> tuple[np.ndarray, int, int]:
    """
    Place a crisp 1:1 square or 16:9 widescreen video inside 1080x1920 with PLAIN BLACK BARS
    (NEVER blurred background — required by many clipping briefs like The 2nd Opinion!).
    Returns (canvas_1080x1920, box_top_y, box_height).
    """
    src_h, src_w = frame.shape[:2]
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    if square:
        box_h = out_w  # 1080x1080 square
        crop_side = max(64, int(round(min(src_w, src_h) / max(1.0, zoom))))
        cx_px = int(round(center_x * src_w))
        cy_px = int(round(center_y * src_h))
        x1 = max(0, min(src_w - crop_side, cx_px - crop_side // 2))
        y1 = max(0, min(src_h - crop_side, cy_px - crop_side // 2))
        patch = cv2.resize(frame[y1 : y1 + crop_side, x1 : x1 + crop_side], (out_w, box_h), interpolation=cv2.INTER_LINEAR)
    else:
        aspect = src_w / max(1, src_h)
        box_h = max(360, min(out_h - 320, int(round(out_w / max(1.2, aspect)))))
        z = max(1.0, zoom)
        cw = max(64, int(round(src_w / z)))
        ch = max(64, int(round(src_h / z)))
        x1 = max(0, min(src_w - cw, int(round(center_x * src_w)) - cw // 2))
        y1 = max(0, min(src_h - ch, int(round(center_y * src_h)) - ch // 2))
        patch = cv2.resize(frame[y1 : y1 + ch, x1 : x1 + cw], (out_w, box_h), interpolation=cv2.INTER_LINEAR)

    # Center slightly upper-middle so bottom captions have clean black breathing room above phone UI
    top_y = max(180, (out_h - box_h) // 2 - 40)
    canvas[top_y : top_y + box_h, 0:out_w] = patch
    return canvas, top_y, box_h


def _crop_frame_wide_blur(
    frame: np.ndarray,
    out_w: int,
    out_h: int,
    *,
    blur_bg: bool = True,
) -> np.ndarray:
    """
    Smart Wide-Frame Fallback for segments (>1.5s) with no prominent speaking face
    (charts, slides, screen-shares, wide action stunts):
      - Fits the full 16:9 frame crisply to width (`out_w`) so ZERO visual content is cropped out.
      - Renders over a subtly darkened + Gaussian-blurred vertical 9:16 fill (or plain black if `blur_bg=False`).
    """
    src_h, src_w = frame.shape[:2]
    if blur_bg:
        # Fast downscale -> heavy blur -> upscale for ultra-smooth, zero-lag blurred backdrop
        bg_small = _crop_frame_9_16(frame, 0.5, 0.5, 1.0, 180, 320)
        bg_small = cv2.GaussianBlur(bg_small, (31, 31), 0)
        canvas = cv2.resize(bg_small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        canvas = (canvas.astype(np.float32) * 0.42).astype(np.uint8)
    else:
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    aspect = src_w / max(1, src_h)
    box_h = max(360, min(out_h - 460, int(round(out_w / max(1.0, aspect)))))
    fit_fg = cv2.resize(frame, (out_w, box_h), interpolation=cv2.INTER_LINEAR)

    # Position slightly upper-middle so captions at ~70% height sit cleanly below the 16:9 frame
    top_y = max(210, (out_h - box_h) // 2 - 70)
    canvas[top_y : top_y + box_h, 0:out_w] = fit_fg
    # Crisp 2px subtle hairline border framing the 16:9 screen-share/chart
    cv2.line(canvas, (0, top_y), (out_w, top_y), (75, 85, 105), 2)
    cv2.line(canvas, (0, top_y + box_h - 1), (out_w, top_y + box_h - 1), (75, 85, 105), 2)
    return canvas


def _prerender_stat_callout(
    stat_text: str,
    subtext: str,
    accent_color_hex: str | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Pre-render a crisp, minimal high-contrast stat callout badge (e.g. '$10M', '99%', '3 Steps')
    shown for 2s above the subtitle safe zone in `viral` mode & `value` preset.
    """
    txt = (stat_text or "").strip()
    if not txt:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_path = settings.fonts_dir / "Montserrat-ExtraBold.ttf"
        if font_path.exists():
            f_big = ImageFont.truetype(str(font_path), 68)
            f_sub = ImageFont.truetype(str(font_path), 28)
        else:
            f_big = ImageFont.load_default()
            f_sub = ImageFont.load_default()

        accent_rgb = (255, 230, 0)
        ah = (accent_color_hex or "").strip().lstrip("#")
        if len(ah) == 6:
            try:
                accent_rgb = (int(ah[0:2], 16), int(ah[2:4], 16), int(ah[4:6], 16))
            except ValueError:
                pass

        dummy = Image.new("RGBA", (900, 260), (0, 0, 0, 0))
        d = ImageDraw.Draw(dummy)
        bb = d.textbbox((0, 0), txt, font=f_big)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        sub = (subtext or "").strip().upper()
        sw, sh = (0, 0)
        if sub:
            sbb = d.textbbox((0, 0), sub, font=f_sub)
            sw, sh = sbb[2] - sbb[0], sbb[3] - sbb[1]

        bar_w = 10
        pad_x = 34
        pad_y = 20
        inner_w = max(tw, sw)
        box_w = min(840, bar_w + 18 + pad_x * 2 + inner_w)
        box_h = pad_y * 2 + th + (sh + 10 if sub else 0) + 12

        img = Image.new("RGBA", (box_w + 12, box_h + 12), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        # Sleek dark-glass pill with crisp accent border & left accent strip
        dr.rounded_rectangle(
            [6, 6, box_w + 6, box_h + 6],
            radius=20,
            fill=(10, 14, 24, 238),
            outline=(*accent_rgb, 210),
            width=3,
        )
        dr.rounded_rectangle(
            [18, 20, 18 + bar_w, box_h - 8],
            radius=5,
            fill=(*accent_rgb, 255),
        )
        tx = 18 + bar_w + 22
        ty = 6 + pad_y - 6
        dr.text((tx, ty), txt, font=f_big, fill=(*accent_rgb, 255))
        if sub:
            dr.text((tx + 2, ty + th + 12), sub, font=f_sub, fill=(235, 242, 252, 240))

        arr = np.array(img)
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        alpha = (arr[:, :, 3:4].astype(np.float32) / 255.0)
        return bgr, alpha
    except Exception:
        return None


def _apply_stat_callout(
    base_frame: np.ndarray,
    stat_bgr: np.ndarray,
    stat_alpha: np.ndarray,
    progress: float,
) -> np.ndarray:
    """Composite a minimal high-contrast stat callout cleanly above the subtitle safe zone (~52% height)."""
    if progress < 0.16:
        p = progress / 0.16
        scale = 0.78 + 0.26 * (1.0 - (1.0 - p) ** 2) - 0.04 * (p ** 3)
        alpha_mult = min(1.0, p * 1.6)
        y_slide = int((1.0 - p) * 18)
    elif progress > 0.84:
        p = max(0.0, (1.0 - progress) / 0.16)
        scale = 0.90 + 0.10 * p
        alpha_mult = p * p
        y_slide = int((1.0 - p) * -12)
    else:
        scale = 1.0
        alpha_mult = 1.0
        y_slide = 0

    if alpha_mult <= 0.02:
        return base_frame

    out_h, out_w = base_frame.shape[:2]
    sh0, sw0 = stat_bgr.shape[:2]
    sw = max(32, int(round(sw0 * scale)))
    sh = max(32, int(round(sh0 * scale)))
    s_bgr = cv2.resize(stat_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
    s_alpha = cv2.resize(stat_alpha, (sw, sh), interpolation=cv2.INTER_LINEAR)
    if s_alpha.ndim == 2:
        s_alpha = s_alpha[:, :, None]

    # Positioned cleanly above the ~70% subtitle safe zone (around y=52% height)
    x0 = max(16, min(out_w - sw - 16, (out_w - sw) // 2))
    y0 = max(240, min(out_h - sh - 680, int(out_h * 0.52) + y_slide))

    result = base_frame.copy()
    roi = result[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32)
    a = np.clip(s_alpha * float(alpha_mult), 0.0, 1.0)
    result[y0 : y0 + sh, x0 : x0 + sw] = (s_bgr.astype(np.float32) * a + roi * (1.0 - a)).astype(np.uint8)
    return result


def _compute_sub_segments_time_map(
    transcript_path: Path,
    base_start: float,
    sub_segments: list[dict[str, Any]],
    *,
    allow_inner_jump_cuts: bool = True,
    min_gap_to_trim: float = 0.40,
    keep_pause_sec: float = 0.16,
) -> tuple[list[tuple[float, float, float, float]], float, float]:
    """
    Build a stitched multi-segment timeline map [(orig_rel_s, orig_rel_e, new_rel_s, xfade_after), ...]
    across 2 tight sub-segments (skipping a boring middle tangent).
    Returns (time_map, total_duration, stitch_at_new_sec).
    The stitch boundary uses a 150ms (0.150s) crossfade; inner jump-cuts use 15ms (0.015s).
    """
    time_map: list[tuple[float, float, float, float]] = []
    cursor = 0.0
    stitch_at = 0.0
    for seg_idx, seg in enumerate(sub_segments):
        s_abs = float(seg["start_sec"])
        e_abs = float(seg["end_sec"])
        inner_map: list[tuple[float, float, float]] | None = None
        if allow_inner_jump_cuts:
            inner_map, _ = _compute_speech_time_map(
                transcript_path,
                s_abs,
                e_abs,
                min_gap_to_trim=min_gap_to_trim,
                keep_pause_sec=keep_pause_sec,
                min_final_duration=4.0,
            )
        if inner_map:
            for k, (os_i, oe_i, _ns_i) in enumerate(inner_map):
                rel_s = max(0.0, (s_abs + os_i) - base_start)
                rel_e = max(rel_s + 0.14, (s_abs + oe_i) - base_start)
                is_end_of_seg0 = (seg_idx == 0 and k == len(inner_map) - 1)
                xf = 0.150 if is_end_of_seg0 else 0.015
                time_map.append((round(rel_s, 3), round(rel_e, 3), round(cursor, 3), xf))
                cursor += (rel_e - rel_s)
        else:
            rel_s = max(0.0, s_abs - base_start)
            rel_e = max(rel_s + 0.20, e_abs - base_start)
            xf = 0.150 if seg_idx == 0 else 0.015
            time_map.append((round(rel_s, 3), round(rel_e, 3), round(cursor, 3), xf))
            cursor += (rel_e - rel_s)
        if seg_idx == 0:
            stitch_at = round(cursor, 3)

    return time_map, round(cursor, 3), stitch_at


def _compute_speech_time_map(
    transcript_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    min_gap_to_trim: float = 0.40,
    keep_pause_sec: float = 0.16,
    min_final_duration: float = 15.0,
) -> tuple[list[tuple[float, float, float]] | None, float]:
    """
    Build a frame-accurate dead-air jump-cut map [(orig_rel_start, orig_rel_end, new_rel_start), ...]
    by trimming silent pauses > `min_gap_to_trim` (default 0.40s) while keeping a 0.08s natural
    breathing buffer around speech (`pad = keep_pause_sec * 0.5`).
    Returns (None, orig_duration) if < 0.6s would be saved or if trimming would drop below min_final_duration.
    """
    orig_dur = max(1.0, end_sec - start_sec)
    if not transcript_path.exists():
        return None, orig_dur
    try:
        import json as _json
        words = _json.loads(transcript_path.read_text(encoding="utf-8")).get("words") or []
    except Exception:
        return None, orig_dur

    rel_words: list[tuple[float, float]] = []
    for w in words:
        ws = float(w.get("start", 0.0))
        we = float(w.get("end", 0.0))
        if we <= start_sec or ws >= end_sec:
            continue
        rel_words.append((max(0.0, ws - start_sec), min(orig_dur, we - start_sec)))
    if len(rel_words) < 6:
        return None, orig_dur

    # Merge adjacent speech spans whenever gap <= min_gap_to_trim (0.08s breathing buffer each side)
    pad = keep_pause_sec * 0.5
    spans: list[list[float]] = [[max(0.0, rel_words[0][0] - pad), min(orig_dur, rel_words[0][1] + pad)]]
    for ws, we in rel_words[1:]:
        s = max(0.0, ws - pad)
        e = min(orig_dur, we + pad)
        if s <= spans[-1][1] + max(0.02, min_gap_to_trim - keep_pause_sec):
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    # Always preserve clean clip start & end tails
    spans[0][0] = 0.0
    spans[-1][1] = orig_dur

    if len(spans) <= 1 or len(spans) > 36:
        return None, orig_dur

    new_dur = sum(e - s for s, e in spans)
    saved = orig_dur - new_dur
    if saved < 0.6 or new_dur < min_final_duration:
        return None, orig_dur

    time_map: list[tuple[float, float, float]] = []
    cursor = 0.0
    for s, e in spans:
        if (e - s) < 0.14:
            continue
        time_map.append((round(s, 3), round(e, 3), round(cursor, 3)))
        cursor += (e - s)
    return (time_map, round(cursor, 3)) if len(time_map) >= 2 else (None, orig_dur)


def _apply_broll_overlay(
    base_frame: np.ndarray,
    broll_img: np.ndarray,
    progress: float,
    style: str,
    face_center_y: float = 0.45,
) -> np.ndarray:
    """
    Composite a contextual B-roll photo with smooth slide/scale in-and-out animation.
    Automatically uses fullscreen if a top card would overlap the speaker's face.
    """
    out_h, out_w = base_frame.shape[:2]
    # Smooth Ken Burns zoom from 1.02 to 1.11 over the cutaway duration
    kb_zoom = 1.02 + 0.09 * float(np.clip(progress, 0.0, 1.0))

    # Smooth in (0..16%) and out (84..100%) animation curves (cubic ease)
    if progress < 0.16:
        p = progress / 0.16
        ease = 1.0 - (1.0 - p) ** 3
        alpha = ease
        slide_y = int((1.0 - ease) * 90)
        card_scale = 0.90 + 0.10 * ease
    elif progress > 0.84:
        p = (1.0 - progress) / 0.16
        ease = 1.0 - (1.0 - p) ** 3
        alpha = ease
        slide_y = int((1.0 - ease) * -60)
        card_scale = 0.92 + 0.08 * ease
    else:
        alpha = 1.0
        slide_y = 0
        card_scale = 1.0

    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 0.02:
        return base_frame

    # Never block the speaker's face: if face is high in frame (<= 0.48), upgrade pip_top to clean fullscreen!
    effective_style = "fullscreen" if (style == "fullscreen" or face_center_y <= 0.48) else "pip_top"

    if effective_style == "fullscreen":
        # Subtle zoom-in on entry + Ken Burns + smooth cross-dissolve in/out
        entry_zoom = kb_zoom + (1.0 - alpha) * 0.06
        overlay = _crop_frame_9_16(broll_img, 0.5, 0.5, entry_zoom, out_w, out_h)
        if alpha >= 0.99:
            return overlay
        return cv2.addWeighted(overlay, alpha, base_frame, 1.0 - alpha, 0.0)

    # Face-safe upper-third card (only used when speaker is lower in frame) with slide+scale in/out
    base_w = int(out_w * 0.84)
    base_h = int(base_w * 9 / 16)
    card_w = max(64, int(round(base_w * card_scale)))
    card_h = max(64, int(round(base_h * card_scale)))
    card = _crop_frame_9_16(broll_img, 0.5, 0.5, kb_zoom, card_w, card_h)
    x0 = max(12, (out_w - card_w) // 2)
    y0 = max(16, min(out_h - card_h - 16, int(out_h * 0.05) + slide_y))

    result = base_frame.copy()
    b = 4
    by1, by2 = max(0, y0 - b), min(out_h, y0 + card_h + b)
    bx1, bx2 = max(0, x0 - b), min(out_w, x0 + card_w + b)
    border_roi = result[by1:by2, bx1:bx2]
    white_border = np.full_like(border_roi, 240)
    result[by1:by2, bx1:bx2] = cv2.addWeighted(
        white_border, alpha * 0.85, border_roi, 1.0 - alpha * 0.85, 0.0
    )

    roi = result[y0 : y0 + card_h, x0 : x0 + card_w]
    result[y0 : y0 + card_h, x0 : x0 + card_w] = cv2.addWeighted(card, alpha, roi, 1.0 - alpha, 0.0)
    return result


def _apply_popup_badge(
    base_frame: np.ndarray,
    label: str,
    icon_img: np.ndarray | None,
    progress: float,
) -> np.ndarray:
    """
    Composite a clean, non-intrusive glassmorphic brand/topic pop-up badge in the top safe zone
    (above the speaker's face and far from bottom subtitles) with a smooth spring pop-in effect.
    """
    out_h, out_w = base_frame.shape[:2]

    # Smooth spring pop-in (0..15%), hold (15..84%), smooth fade-out (84..100%)
    if progress < 0.15:
        p = progress / 0.15
        # Subtle overshoot spring curve (0.78 -> 1.04 -> 1.0)
        scale = 0.78 + 0.26 * (1.0 - (1.0 - p) ** 2) - 0.04 * (p ** 3)
        alpha = min(1.0, p * 1.4)
        y_slide = int((1.0 - p) * 24)
    elif progress > 0.84:
        p = (1.0 - progress) / 0.16
        scale = 0.92 + 0.08 * p
        alpha = max(0.0, p)
        y_slide = int((1.0 - p) * -14)
    else:
        scale = 1.0
        alpha = 1.0
        y_slide = 0

    if alpha <= 0.02:
        return base_frame

    # Measure badge dimensions dynamically based on label length
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 1.15
    thickness = 2
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
    icon_size = 76 if icon_img is not None else 0
    pad_x = 28
    gap = 20 if icon_size else 0
    badge_w = min(int(out_w * 0.78), pad_x * 2 + icon_size + gap + tw)
    badge_h = max(108, th + 54)

    # Render badge onto a clean canvas
    canvas = np.full((badge_h, badge_w, 3), (28, 22, 18), dtype=np.uint8)  # sleek slate-900 BGR
    # Crisp subtle indigo-tinted border
    cv2.rectangle(canvas, (1, 1), (badge_w - 2, badge_h - 2), (160, 120, 95), 2, cv2.LINE_AA)

    cur_x = pad_x
    if icon_img is not None:
        # Place logo inside a clean white square badge so dark logos (like Amazon) pop clearly!
        iy0 = (badge_h - icon_size) // 2
        white_bg = np.full((icon_size, icon_size, 3), 250, dtype=np.uint8)
        inner_pad = 8
        inner_sz = icon_size - inner_pad * 2
        resized_icon = cv2.resize(icon_img, (inner_sz, inner_sz), interpolation=cv2.INTER_AREA)
        if resized_icon.ndim == 3 and resized_icon.shape[2] == 4:
            ia = (resized_icon[:, :, 3:4].astype(np.float32) / 255.0)
            rgb = resized_icon[:, :, :3].astype(np.float32)
            bg = white_bg[inner_pad : inner_pad + inner_sz, inner_pad : inner_pad + inner_sz].astype(np.float32)
            white_bg[inner_pad : inner_pad + inner_sz, inner_pad : inner_pad + inner_sz] = (
                rgb * ia + bg * (1.0 - ia)
            ).astype(np.uint8)
        elif resized_icon.ndim == 3 and resized_icon.shape[2] == 3:
            white_bg[inner_pad : inner_pad + inner_sz, inner_pad : inner_pad + inner_sz] = resized_icon
        canvas[iy0 : iy0 + icon_size, cur_x : cur_x + icon_size] = white_bg
        cur_x += icon_size + gap

    # Draw crisp white label text
    text_y = (badge_h + th) // 2 - 2
    cv2.putText(canvas, label, (cur_x, text_y), font, font_scale, (248, 250, 252), thickness, cv2.LINE_AA)

    # Apply spring scale
    sw = max(32, int(round(badge_w * scale)))
    sh = max(32, int(round(badge_h * scale)))
    scaled = cv2.resize(canvas, (sw, sh), interpolation=cv2.INTER_LINEAR)

    # Place in safe margin: high top (y=4.5%) so it stays above the speaker's forehead,
    # never blocking the face or bottom captions
    x0 = max(12, min(out_w - sw - 12, (out_w - sw) // 2))
    y0 = max(16, min(out_h - sh - 16, int(out_h * 0.045) + y_slide))

    result = base_frame.copy()
    roi = result[y0 : y0 + sh, x0 : x0 + sw]
    blend_alpha = float(np.clip(alpha * 0.92, 0.0, 0.95))
    result[y0 : y0 + sh, x0 : x0 + sw] = cv2.addWeighted(scaled, blend_alpha, roi, 1.0 - blend_alpha, 0.0)
    return result


def _prerender_top_hook_overlay(
    hook_text: str,
    box_style: str,
    out_w: int,
    accent_color_hex: str | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Pre-render a crisp viral top hook badge/banner (high-contrast rounded card with channel-accent
    border for Growth Mode OR white per-line card matching Content Rewards samples) using Pillow.
    Returns (bgr_image, alpha_mask_float32) or None.
    """
    text = (hook_text or "").strip()
    if not text or box_style == "none":
        return None
    try:
        import textwrap
        from PIL import Image, ImageDraw, ImageFont

        font_path = settings.fonts_dir / "Montserrat-ExtraBold.ttf"
        font_size = 46
        if font_path.exists():
            font = ImageFont.truetype(str(font_path), font_size)
        else:
            font = ImageFont.load_default()

        # Wrap neatly to 2-3 balanced lines (~26 chars per line)
        lines = textwrap.wrap(text, width=27)[:3]
        if not lines:
            return None

        is_dark = box_style == "dark_box_white_text"
        bg_rgba = (12, 16, 26, 240) if is_dark else (255, 255, 255, 246)
        fg_rgba = (250, 252, 255, 255) if is_dark else (15, 18, 24, 255)
        accent_rgba = None
        if accent_color_hex:
            ah = accent_color_hex.strip().lstrip("#")
            if len(ah) == 6:
                try:
                    accent_rgba = (int(ah[0:2], 16), int(ah[2:4], 16), int(ah[4:6], 16), 255)
                except ValueError:
                    accent_rgba = None

        pad_x = 28
        pad_y = 14
        line_gap = 6
        dummy = Image.new("RGBA", (out_w, 400), (0, 0, 0, 0))
        draw = ImageDraw.Draw(dummy)

        line_sizes: list[tuple[int, int]] = []
        for ln in lines:
            bbox = draw.textbbox((0, 0), ln, font=font)
            line_sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))

        max_tw = max(w for w, _ in line_sizes)
        row_h = max(h for _, h in line_sizes) + pad_y * 2
        total_w = min(out_w - 80, max_tw + pad_x * 2 + 24)
        total_h = len(lines) * row_h + (len(lines) - 1) * line_gap + 20

        img = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        cur_y = 10
        for ln, (tw, th) in zip(lines, line_sizes):
            bw = min(total_w - 8, tw + pad_x * 2)
            bx0 = (total_w - bw) // 2
            bx1 = bx0 + bw
            by0 = cur_y
            by1 = cur_y + row_h
            d.rounded_rectangle(
                [bx0, by0, bx1, by1],
                radius=16,
                fill=bg_rgba,
                outline=accent_rgba if (is_dark and accent_rgba) else None,
                width=3 if (is_dark and accent_rgba) else 0,
            )
            tx = (total_w - tw) // 2
            ty = by0 + (row_h - th) // 2 - 4
            d.text((tx, ty), ln, font=font, fill=fg_rgba)
            cur_y += row_h + line_gap

        arr = np.array(img)  # RGBA
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        alpha = (arr[:, :, 3:4].astype(np.float32) / 255.0)
        return bgr, alpha
    except Exception:
        return None


_EMOJI_SPRITE_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _prerender_emoji_sprite(emoji_char: str, size_px: int = 112) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Render a crisp full-color Windows Segoe UI Emoji sprite with a soft drop shadow via Pillow.
    Returns (bgr_image, alpha_mask_float32) or None.
    """
    if emoji_char in _EMOJI_SPRITE_CACHE:
        return _EMOJI_SPRITE_CACHE[emoji_char]
    font_path = Path(r"C:\Windows\Fonts\seguiemj.ttf")
    if not font_path.exists():
        return None
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont

        # Segoe UI Emoji COLR renders crisply at standard size ~109pt
        font = ImageFont.truetype(str(font_path), 109)
        canvas_sz = 160
        fg = Image.new("RGBA", (canvas_sz, canvas_sz), (0, 0, 0, 0))
        d = ImageDraw.Draw(fg)
        d.text((22, 18), emoji_char, font=font, embedded_color=True)

        bbox = fg.getbbox()
        if not bbox:
            return None
        cropped = fg.crop(bbox)
        # Fit cleanly inside size_px with margin for soft drop shadow
        pad = 12
        inner = max(32, size_px - pad * 2)
        cropped.thumbnail((inner, inner), Image.Resampling.LANCZOS)

        out = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
        ox = (size_px - cropped.width) // 2
        oy = (size_px - cropped.height) // 2

        # Soft dark drop shadow so emoji pops against bright footage
        shadow_alpha = cropped.split()[3].point(lambda a: int(a * 0.55))
        shadow = Image.new("RGBA", cropped.size, (0, 0, 0, 0))
        shadow.putalpha(shadow_alpha)
        shadow_layer = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
        shadow_layer.paste(shadow, (ox, oy + 4))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=4))

        out = Image.alpha_composite(out, shadow_layer)
        out.paste(cropped, (ox, oy), cropped)

        arr = np.array(out)
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        alpha = (arr[:, :, 3:4].astype(np.float32) / 255.0)
        _EMOJI_SPRITE_CACHE[emoji_char] = (bgr, alpha)
        return bgr, alpha
    except Exception:
        return None


def _apply_caption_emoji(
    base_frame: np.ndarray,
    emoji_bgr: np.ndarray,
    emoji_alpha: np.ndarray,
    progress: float,
    caption_margin_v: int = 420,
) -> np.ndarray:
    """
    Composite a full-color caption emoji right above the active subtitle line with a
    snappy spring pop-in (0..22%), subtle float, and smooth fade-out (82..100%).
    """
    if progress < 0.22:
        p = progress / 0.22
        # Spring overshoot: 0.55 -> 1.12 -> 1.0
        scale = 0.55 + 0.57 * (1.0 - (1.0 - p) ** 2) - 0.12 * (p ** 3)
        alpha_mult = min(1.0, p * 1.5)
        y_float = int((1.0 - p) * 20)
    elif progress > 0.82:
        p = max(0.0, (1.0 - progress) / 0.18)
        scale = 0.85 + 0.15 * p
        alpha_mult = p * p
        y_float = int((1.0 - p) * -12)
    else:
        scale = 1.0
        alpha_mult = 1.0
        # Gentle 4px float while held
        y_float = int(round(-4.0 * np.sin((progress - 0.22) * np.pi / 0.60)))

    if alpha_mult <= 0.02:
        return base_frame

    out_h, out_w = base_frame.shape[:2]
    eh, ew = emoji_bgr.shape[:2]
    sw = max(24, int(round(ew * scale)))
    sh = max(24, int(round(eh * scale)))
    s_bgr = cv2.resize(emoji_bgr, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    s_alpha = cv2.resize(emoji_alpha, (sw, sh), interpolation=cv2.INTER_LINEAR)
    if s_alpha.ndim == 2:
        s_alpha = s_alpha[:, :, None]

    # Position cleanly in the upper safe zone (16.5% height — cleanly above the speaker's head,
    # NEVER blocking the speaker's face, chin, or mouth!)
    x0 = max(12, min(out_w - sw - 12, (out_w - sw) // 2))
    y0 = max(140, min(out_h - sh - 140, int(out_h * 0.165) + y_float))

    result = base_frame.copy()
    roi = result[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32)
    a = np.clip(s_alpha * float(alpha_mult), 0.0, 1.0)
    result[y0 : y0 + sh, x0 : x0 + sw] = (s_bgr.astype(np.float32) * a + roi * (1.0 - a)).astype(np.uint8)
    return result


def _remove_logo_background(im_rgba):
    """
    Remove solid/near-solid outer background from opaque logo images (JPG/WEBP/opaque PNG)
    using border-connected flood-fill + soft anti-aliased edge feathering.
    If the image already has genuine transparency along its border, returns it unchanged.
    """
    from PIL import Image

    arr = np.array(im_rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 4 or w < 4:
        return im_rgba

    # Collect border pixels (top/bottom rows + left/right columns)
    border_rgba = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    # If the logo already has a transparent background (>= 15% of border pixels are transparent), keep it as-is
    if float(np.mean(border_rgba[:, 3] < 200)) >= 0.15:
        return im_rgba

    # Estimate dominant background color from the 4 corners + median of opaque border pixels
    opaque_border_rgb = border_rgba[border_rgba[:, 3] >= 200][:, :3]
    if len(opaque_border_rgb) == 0:
        return im_rgba
    bg_rgb = np.median(opaque_border_rgb, axis=0).astype(np.float32)

    # Check if the border is actually a uniform/near-uniform background (avoid nuking full-bleed photos)
    border_dist = np.linalg.norm(opaque_border_rgb.astype(np.float32) - bg_rgb, axis=1)
    if float(np.mean(border_dist <= 45.0)) < 0.60:
        return im_rgba

    rgb = arr[:, :, :3].astype(np.float32)
    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Detect chroma-key green screen background (e.g. #00FF00 / #00B140 studio green)
    is_green_screen = (bg_rgb[1] >= 120.0) and (bg_rgb[1] > bg_rgb[0] + 40.0) and (bg_rgb[1] > bg_rgb[2] + 40.0)

    if is_green_screen:
        # Chroma-key green screen removal: removes outer AND enclosed green-screen cutouts + despills green fringe!
        green_excess = g_ch - np.maximum(r_ch, b_ch)
        bg_mask = (green_excess >= 42.0) & (g_ch >= 85.0)
        fringe = (~bg_mask) & (green_excess >= 14.0) & (g_ch >= 55.0)

        new_alpha = arr[:, :, 3].astype(np.float32)
        new_alpha[bg_mask] = 0.0
        if np.any(fringe):
            ramp = np.clip(1.0 - ((green_excess[fringe] - 14.0) / 28.0), 0.0, 1.0)
            new_alpha[fringe] = new_alpha[fringe] * ramp

        # Despill: clamp green channel on surviving edge pixels so ZERO green halo remains
        out = arr.copy()
        spill_mask = (~bg_mask) & (green_excess > 8.0)
        if np.any(spill_mask):
            max_rb = np.maximum(r_ch[spill_mask], b_ch[spill_mask])
            out_g = out[:, :, 1].astype(np.float32)
            out_g[spill_mask] = np.minimum(out_g[spill_mask], max_rb + 6.0)
            out[:, :, 1] = np.clip(out_g, 0, 255).astype(np.uint8)

        new_alpha = cv2.GaussianBlur(new_alpha, (3, 3), 0.5)
        new_alpha[bg_mask] = 0.0
        out[:, :, 3] = np.clip(new_alpha, 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    dist = np.linalg.norm(rgb - bg_rgb, axis=2)

    # Border-connected flood-fill mask so interior details matching bg color are preserved
    bg_candidate = (dist <= 36.0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(bg_candidate, connectivity=8)
    edge_labels = set(np.unique(labels[0, :]).tolist())
    edge_labels.update(np.unique(labels[-1, :]).tolist())
    edge_labels.update(np.unique(labels[:, 0]).tolist())
    edge_labels.update(np.unique(labels[:, -1]).tolist())
    edge_labels.discard(0)

    if not edge_labels:
        return im_rgba

    bg_mask = np.isin(labels, list(edge_labels))
    # Soft feather fringe: pixels immediately adjacent to bg_mask within a slightly wider color tolerance
    dilated = cv2.dilate(bg_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    fringe = dilated & (~bg_mask) & (dist <= 62.0)

    new_alpha = arr[:, :, 3].astype(np.float32)
    new_alpha[bg_mask] = 0.0
    if np.any(fringe):
        # Smooth ramp from 0 at dist=36 to original alpha at dist=62
        ramp = np.clip((dist[fringe] - 36.0) / 26.0, 0.0, 1.0)
        new_alpha[fringe] = new_alpha[fringe] * ramp

    # Light 1px alpha smoothing to remove jagged edges without hurting crispness
    new_alpha = cv2.GaussianBlur(new_alpha, (3, 3), 0.55)
    new_alpha[bg_mask] = 0.0

    out = arr.copy()
    out[:, :, 3] = np.clip(new_alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def _prerender_corner_logo(
    logo_path: str | Path,
    max_w: int = 165,
    max_h: int = 110,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load a campaign brand logo image (PNG/JPG/WEBP), automatically remove solid outer backgrounds
    if opaque, trim transparent margins, resize to a clean small corner size (<= 165x110 px on 1080x1920),
    and add a soft drop shadow for legibility.
    Returns (bgr_image, alpha_mask_float32) or None.
    """
    p = Path(logo_path)
    if not p.exists():
        return None
    try:
        from PIL import Image, ImageFilter

        im = Image.open(p).convert("RGBA")
        im = _remove_logo_background(im)
        bbox = im.getbbox()
        if bbox:
            im = im.crop(bbox)
        im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        pad = 8
        cw, ch = im.width + pad * 2, im.height + pad * 2
        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

        # Subtle dark drop shadow so white or dark logos remain crisp on any background
        sh_alpha = im.split()[3].point(lambda a: int(a * 0.45))
        shadow = Image.new("RGBA", im.size, (0, 0, 0, 0))
        shadow.putalpha(sh_alpha)
        sh_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        sh_layer.paste(shadow, (pad, pad + 3))
        sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=3))

        canvas = Image.alpha_composite(canvas, sh_layer)
        canvas.paste(im, (pad, pad), im)

        arr = np.array(canvas)
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        alpha = (arr[:, :, 3:4].astype(np.float32) / 255.0)
        return bgr, alpha
    except Exception:
        return None


def _apply_corner_logo(
    frame: np.ndarray,
    logo_bgr: np.ndarray,
    logo_alpha: np.ndarray,
    opacity: float = 0.88,
    position: str = "top_right",
    top_safe_y: int = 175,
) -> np.ndarray:
    """
    Composite a small brand logo/watermark cleanly in the universal Shorts/TikTok corner safe zone
    (default y=175 clears top status/search bars; letterbox mode aligns cleanly to the video frame).
    """
    out_h, out_w = frame.shape[:2]
    lh, lw = logo_bgr.shape[:2]
    pos = (position or "top_right").strip().lower()
    if pos == "top_left":
        x0, y0 = 42, top_safe_y
    elif pos == "bottom_left":
        x0, y0 = 42, max(top_safe_y, out_h - lh - 260)
    elif pos == "bottom_right":
        x0, y0 = max(12, out_w - lw - 42), max(top_safe_y, out_h - lh - 260)
    else:  # top_right (default)
        x0, y0 = max(12, out_w - lw - 42), top_safe_y
    if y0 + lh >= out_h or x0 + lw >= out_w:
        return frame
    roi = frame[y0 : y0 + lh, x0 : x0 + lw].astype(np.float32)
    a = np.clip(logo_alpha * float(opacity), 0.0, 1.0)
    frame[y0 : y0 + lh, x0 : x0 + lw] = (logo_bgr.astype(np.float32) * a + roi * (1.0 - a)).astype(np.uint8)
    return frame


def _build_bottom_caption_scrim(out_w: int, out_h: int) -> tuple[int, np.ndarray]:
    """
    Precompute a fast integer fixed-point gradient (0..256 scale) for the bottom 32% of the frame
    so animated captions stay razor-sharp with ~3x faster CPU throughput than float32 per frame.
    """
    scrim_h = int(out_h * 0.32)
    start_y = out_h - scrim_h
    ramp = np.linspace(0.0, 0.38, scrim_h, dtype=np.float32) ** 1.35
    scale_u16 = np.clip(np.round((1.0 - ramp) * 256.0), 0, 256).astype(np.uint16).reshape(scrim_h, 1, 1)
    return start_y, scale_u16


def _apply_retention_progress_bar(
    frame: np.ndarray,
    progress: float,
    accent_bgr: tuple[int, int, int] = (35, 210, 255),
) -> None:
    """Draw an ultra-thin 4px retention progress bar along the very top edge (in-place, zero allocation)."""
    out_w = frame.shape[1]
    bar_h = 4
    fill_w = max(1, min(out_w, int(round(out_w * float(np.clip(progress, 0.0, 1.0))))))
    frame[0:bar_h, :] = (frame[0:bar_h, :].astype(np.float32) * 0.45).astype(np.uint8)
    frame[0:bar_h, 0:fill_w] = accent_bgr


def _apply_top_hook_box(
    base_frame: np.ndarray,
    hook_bgr: np.ndarray,
    hook_alpha: np.ndarray,
    t_rel: float,
    hook_duration: float = 5.5,
    y_ratio: float = 0.115,
) -> np.ndarray:
    """Composite pre-rendered top hook box cleanly at top of frame with smooth slide + fade-in/out."""
    if t_rel > hook_duration:
        return base_frame
    fade = 1.0
    y_offset = 0
    if t_rel < 0.28:
        p = t_rel / 0.28
        ease = 1.0 - (1.0 - p) ** 3
        fade = ease
        y_offset = int((1.0 - ease) * -22)
    elif t_rel > (hook_duration - 0.35):
        p = max(0.0, (hook_duration - t_rel) / 0.35)
        fade = p * p
        y_offset = int((1.0 - p) * -14)
    if fade <= 0.02:
        return base_frame

    out_h, out_w = base_frame.shape[:2]
    hh, hw = hook_bgr.shape[:2]
    x0 = max(12, (out_w - hw) // 2)
    y0 = max(14, int(out_h * y_ratio) + y_offset)
    if y0 + hh >= out_h or x0 + hw >= out_w:
        return base_frame

    result = base_frame.copy()
    roi = result[y0 : y0 + hh, x0 : x0 + hw].astype(np.float32)
    a = hook_alpha * float(fade)
    result[y0 : y0 + hh, x0 : x0 + hw] = (hook_bgr.astype(np.float32) * a + roi * (1.0 - a)).astype(np.uint8)
    return result


def _prerender_top_hook_png(
    hook_text: str,
    box_style: str,
    out_w: int,
    out_png_path: Path,
    accent_color_hex: str | None = None,
) -> Path | None:
    """Save a pre-rendered transparent RGBA PNG of the top hook banner for ultra-fast FFmpeg burn-in."""
    res = _prerender_top_hook_overlay(hook_text, box_style, out_w, accent_color_hex=accent_color_hex)
    if res is None:
        return None
    bgr, alpha = res
    bgra = np.dstack([bgr, np.clip(np.round(alpha[:, :, 0] * 255.0), 0, 255).astype(np.uint8)])
    cv2.imwrite(str(out_png_path), bgra)
    return out_png_path


def burn_overlays_onto_clean_clip(
    *,
    clip_id: int,
    clean_video_path: str | Path,
    ass_path: str | Path,
    out_path: str | Path,
    hook_banner_text: str = "",
    hook_box_style: str = "dark_box_white_text",
    hook_duration: float = 3.5,
    hook_y_ratio: float = 0.088,
    accent_color_hex: str | None = None,
    trim_start_sec: float = 0.0,
    trim_duration_sec: float | None = None,
) -> Path:
    """
    Stage B / Fast Re-burn (~2s on h264_nvenc):
    Burns the .ass subtitle overlay + optional top hook banner PNG directly onto the cached
    un-subtitled `clip_{id}_clean.mp4` WITHOUT re-running Whisper or face tracking.
    Supports instant inward start/end trim nudges too!
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found in PATH.")

    clean_p = Path(clean_video_path)
    ass_p = Path(ass_path)
    out_p = Path(out_path)
    if not clean_p.exists():
        raise FileNotFoundError(f"Clean pre-burn video missing: {clean_p}")

    encoder = detect_video_encoder()
    ass_escaped = _escape_ffmpeg_filter_path(ass_p)
    fonts_escaped = _escape_ffmpeg_filter_path(settings.fonts_dir)

    hook_png: Path | None = None
    if hook_banner_text.strip() and hook_box_style != "none" and hook_duration > 0.2:
        tmp_png = settings.subtitles_dir / f"clip_{clip_id}_hook.png"
        hook_png = _prerender_top_hook_png(
            hook_banner_text.strip(),
            hook_box_style,
            settings.output_width,
            tmp_png,
            accent_color_hex=accent_color_hex,
        )

    tmp_out = out_p.with_name(f"{out_p.stem}_reburn_tmp{out_p.suffix}")
    cmd: list[str] = [ffmpeg, "-y"]

    is_trimmed = (trim_start_sec > 0.01) or (trim_duration_sec is not None)
    if trim_start_sec > 0.01:
        cmd.extend(["-ss", f"{trim_start_sec:.3f}"])
    if trim_duration_sec is not None and trim_duration_sec > 0.5:
        cmd.extend(["-t", f"{trim_duration_sec:.3f}"])
    cmd.extend(["-i", str(clean_p)])

    if hook_png and hook_png.exists():
        h_dur = max(0.8, float(hook_duration))
        fade_out_st = max(0.3, h_dur - 0.30)
        y_px = max(14, int(round(settings.output_height * hook_y_ratio)))
        cmd.extend(["-loop", "1", "-t", f"{h_dur + 0.15:.3f}", "-i", str(hook_png)])
        v_filter = (
            f"[1:v]format=rgba,fade=t=in:st=0:d=0.25:alpha=1,fade=t=out:st={fade_out_st:.3f}:d=0.30:alpha=1[hook];"
            f"[0:v][hook]overlay=x=(W-w)/2:y={y_px}:eof_action=pass:enable='between(t,0,{h_dur:.3f})'[vhook];"
            f"[vhook]ass='{ass_escaped}':fontsdir='{fonts_escaped}'[vout]"
        )
        cmd.extend(["-filter_complex", v_filter, "-map", "[vout]", "-map", "0:a?"])
    else:
        cmd.extend(["-vf", f"ass='{ass_escaped}':fontsdir='{fonts_escaped}'", "-map", "0:v", "-map", "0:a?"])

    if encoder == "h264_nvenc":
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p"])

    if is_trimmed:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.extend(["-c:a", "copy"])

    cmd.extend(["-movflags", "+faststart", str(tmp_out)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if hook_png:
        hook_png.unlink(missing_ok=True)
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg fast re-burn failed (code {res.returncode}): {res.stderr[-600:]}")

    tmp_out.replace(out_p)
    return out_p


def fast_reburn_clip(
    *,
    clip_id: int,
    clean_video_path: str | Path,
    rendered_words: list[dict[str, Any]],
    plan: dict[str, Any],
    hook_banner_text: str | None = None,
    trim_start_offset: float = 0.0,
    trim_end_cut: float = 0.0,
) -> tuple[Path, Path, float]:
    """
    Re-build `.ass` subtitles + optional top hook banner and re-burn directly onto `clip_{id}_clean.mp4`
    in seconds (zero Whisper, zero face tracking). Returns (rendered_mp4_path, ass_path, new_duration_sec).
    """
    from modules.downloader import probe_video_metadata

    clean_p = Path(clean_video_path)
    meta = probe_video_metadata(clean_p)
    clean_dur = max(1.0, float(meta.get("duration_sec") or 0.0))

    trim_s = max(0.0, float(trim_start_offset))
    trim_e = max(0.0, float(trim_end_cut))
    new_dur = max(3.0, round(clean_dur - trim_s - trim_e, 3))
    use_trim_dur = new_dur if (trim_s > 0.01 or trim_e > 0.01) else None

    preset_prof = resolve_preset_profile(plan.get("resolved_preset") or plan.get("channel_preset"))
    mode_prof = resolve_mode_profile(plan.get("resolved_mode"))
    sample_style = dict(plan.get("sample_style")) if isinstance(plan.get("sample_style"), dict) else None
    accent_color_hex = str(
        (preset_prof["accent_color"] if preset_prof else "")
        or plan.get("accent_color")
        or (sample_style.get("caption_color_hex") if sample_style else "")
        or ""
    ).strip() or None
    emphasis_words = [str(w).strip() for w in (plan.get("emphasis_words") or []) if str(w).strip()]

    ass_path = build_animated_ass(
        transcript_path="",
        start_sec=0.0,
        end_sec=new_dur,
        clip_id=clip_id,
        sample_style=sample_style,
        emphasis_words=emphasis_words,
        accent_color_hex=accent_color_hex,
        content_preset_key=preset_prof["key"] if preset_prof else None,
        words_override=rendered_words,
        words_are_relative=True,
        trim_start_offset=trim_s,
        trim_max_dur=use_trim_dur,
    )

    eff_hook = (
        hook_banner_text.strip()
        if hook_banner_text is not None
        else str(plan.get("hook_banner_text") or plan.get("hook_text") or "").strip()
    )
    hook_style = str(plan.get("hook_box_style") or ("dark_box_white_text" if eff_hook else "none"))
    if eff_hook and hook_style == "none":
        hook_style = "dark_box_white_text"
    hook_dur = float(plan.get("hook_banner_duration") or (mode_prof["hook_banner_sec"] if mode_prof and mode_prof["enable_hook_banner"] else 3.5))
    hook_y = float(plan.get("hook_banner_y_ratio") or 0.088)

    out_path = settings.rendered_clips_dir / f"clip_{clip_id}.mp4"
    burn_overlays_onto_clean_clip(
        clip_id=clip_id,
        clean_video_path=clean_p,
        ass_path=ass_path,
        out_path=out_path,
        hook_banner_text=eff_hook,
        hook_box_style=hook_style,
        hook_duration=hook_dur,
        hook_y_ratio=hook_y,
        accent_color_hex=accent_color_hex,
        trim_start_sec=trim_s,
        trim_duration_sec=use_trim_dur,
    )
    return out_path, ass_path, new_dur


def _detect_baked_lower_third(
    src_path: Path,
    video_start_sec: float,
    video_end_sec: float,
) -> bool:
    """
    Sample 5 frames across the clip to detect bright horizontal lower-third banners/graphics
    baked into the source podcast (e.g. Netflix schedule bars) in the 68%–86% vertical zone.
    Returns True if >= 2 sampled frames show a bright horizontal graphic bar so subtitles can be lifted.
    """
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return False
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        dur = max(1.0, video_end_sec - video_start_sec)
        hits = 0
        for frac in (0.15, 0.32, 0.50, 0.68, 0.85):
            t_s = video_start_sec + dur * frac
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_s * fps)))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            h, w = fr.shape[:2]
            # Check center-horizontal strip of the lower-third band where 9:16 crop & subtitles sit
            y1, y2 = int(h * 0.68), int(h * 0.86)
            x1, x2 = int(w * 0.25), int(w * 0.75)
            roi = fr[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            # A baked-in white/bright lower-third card has a wide horizontal band of bright pixels (>210)
            row_bright_frac = (gray > 210).mean(axis=1)
            if float((row_bright_frac > 0.38).mean()) >= 0.14:
                hits += 1
        return hits >= 2
    except Exception:
        return False
    finally:
        cap.release()


def render_clip(
    *,
    clip_id: int,
    source_video_path: str | Path,
    transcript_path: str | Path,
    start_sec: float,
    end_sec: float,
    plan: dict[str, Any],
    on_progress: Callable[[float, str], None] | None = None,
    on_stage_progress: Callable[[str, float, str], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    video_time_offset: float = 0.0,
) -> tuple[Path, Path]:
    """
    Render a 1080x1920 9:16 YouTube Short with:
      - Active speaker EMA-smoothed crop + zoom cues
      - Word-level animated .ass captions
      - SFX cues (whoosh, pop, riser, boom)
      - Auto-ducked background music via FFmpeg sidechaincompress
      - h264_nvenc GPU encoding with automatic libx264 fallback
    Returns (rendered_mp4_path, subtitle_ass_path).
    """
    settings.ensure_directories()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found in PATH.")

    src_path = Path(source_video_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Source video missing: {src_path}")

    # Snap start_sec / end_sec to complete word boundaries so the ending word is NEVER cut off
    tr_file = Path(transcript_path)
    if tr_file.exists():
        try:
            import json as _json
            tr_data = _json.loads(tr_file.read_text(encoding="utf-8"))
            words_list = tr_data.get("words") or []
            if words_list:
                clip_words = [w for w in words_list if float(w["end"]) > start_sec and float(w["start"]) < end_sec]
                if clip_words:
                    snapped_start = max(0.0, float(clip_words[0]["start"]) - 0.12)
                    snapped_end = float(clip_words[-1]["end"]) + 0.35
                    if (snapped_end - snapped_start) <= 59.5:
                        start_sec = snapped_start
                        end_sec = snapped_end
        except Exception:
            pass

    orig_duration = max(1.0, end_sec - start_sec)
    sample_style = dict(plan.get("sample_style")) if isinstance(plan.get("sample_style"), dict) else None

    # Resolve channel-agnostic Preset / Mood / Mode profiles (with clean fallback to legacy channel_preset & CR rules)
    preset_prof = resolve_preset_profile(plan.get("resolved_preset") or plan.get("channel_preset"))
    mood_prof = resolve_mood_profile(plan.get("resolved_mood"))
    mode_prof = resolve_mode_profile(plan.get("resolved_mode"))
    legacy_ch_preset = get_channel_preset(str(plan.get("channel_preset") or "").strip().lower())
    is_growth_mode = bool(plan.get("is_manual_mode", False)) or bool(preset_prof or mood_prof or mode_prof or legacy_ch_preset)

    accent_color_hex = str(
        (preset_prof["accent_color"] if preset_prof else "")
        or plan.get("accent_color")
        or (legacy_ch_preset["accent_color"] if legacy_ch_preset else "")
        or (sample_style.get("caption_color_hex") if sample_style else "")
        or ""
    ).strip() or None
    accent_bgr = _hex_to_bgr_tuple(accent_color_hex)

    # Apply mode-specific caption preset unless explicitly overridden by a sample style
    if mode_prof and not (sample_style and sample_style.get("uses_top_hook_box")):
        sample_style = dict(sample_style or {})
        if not sample_style.get("caption_style"):
            sample_style["caption_style"] = mode_prof["caption_preset"]
        if accent_color_hex:
            sample_style["caption_color_hex"] = accent_color_hex

    framing_mode = str(
        plan.get("framing_mode")
        or (sample_style.get("framing_mode") if sample_style else "")
        or "vertical_9_16"
    ).strip().lower()

    # Mode Engine -> Dead-Air Jump-Cut Pacing (respects mode_prof, settings.enable_jump_cuts & per-clip toggle)
    if mode_prof is not None:
        allow_silence_cuts = (
            bool(settings.enable_jump_cuts)
            and bool(mode_prof["enable_jump_cuts"])
            and bool(plan.get("allow_silence_cuts", True))
            and not bool(plan.get("no_clickbait", False))
        )
        _min_gap = float(mode_prof["jump_cut_gap_sec"])
        _keep_pause = float(mode_prof["keep_pause_sec"])
    else:
        allow_silence_cuts = (
            bool(settings.enable_jump_cuts)
            and bool(plan.get("allow_silence_cuts", True))
            and not bool(plan.get("no_clickbait", False))
        )
        cutting_intensity = str(plan.get("cutting_intensity") or "smart_auto").strip().lower()
        if cutting_intensity == "aggressive":
            _min_gap, _keep_pause = 0.35, 0.16
        elif cutting_intensity == "smooth":
            _min_gap, _keep_pause = 0.60, 0.18
        else:
            _min_gap, _keep_pause = 0.40, 0.16

    min_req_dur = float(plan.get("min_clip_seconds") or 15.0)
    sub_segments = plan.get("sub_segments") if isinstance(plan.get("sub_segments"), list) else []
    has_two_sub_segs = (
        len(sub_segments) == 2
        and float(sub_segments[0].get("end_sec", 0)) > float(sub_segments[0].get("start_sec", 0))
        and float(sub_segments[1].get("end_sec", 0)) > float(sub_segments[1].get("start_sec", 0))
    )

    # time_map entries: (orig_rel_start, orig_rel_end, new_rel_start, xfade_after_sec)
    time_map: list[tuple[float, float, float, float]] | None = None
    stitch_at_sec: float | None = None
    duration = orig_duration
    if has_two_sub_segs:
        start_sec = float(sub_segments[0]["start_sec"])
        end_sec = float(sub_segments[1]["end_sec"])
        orig_duration = max(1.0, end_sec - start_sec)
        time_map, duration, stitch_at_sec = _compute_sub_segments_time_map(
            tr_file,
            start_sec,
            sub_segments,
            allow_inner_jump_cuts=allow_silence_cuts,
            min_gap_to_trim=_min_gap,
            keep_pause_sec=_keep_pause,
        )
    elif allow_silence_cuts:
        raw_tm, duration = _compute_speech_time_map(
            tr_file,
            start_sec,
            end_sec,
            min_gap_to_trim=_min_gap,
            keep_pause_sec=_keep_pause,
            min_final_duration=max(12.0, min_req_dur),
        )
        if raw_tm:
            time_map = [(s, e, ns, 0.015) for (s, e, ns) in raw_tm]

    speed_factor = float(
        plan.get("speed_factor")
        or (legacy_ch_preset.get("default_speed") if legacy_ch_preset else 1.0)
        or settings.growth_speed_factor
        or 1.0
    )
    speed_factor = float(np.clip(speed_factor, 1.0, 1.05))

    proofread_words = plan.get("proofread_words") if isinstance(plan.get("proofread_words"), list) and plan.get("proofread_words") else None
    rendered_words_out: list[dict[str, Any]] = []
    profanity_mute_windows: list[tuple[float, float]] = []
    emphasis_words = [str(w).strip() for w in (plan.get("emphasis_words") or []) if str(w).strip()]
    video_start_sec = max(0.0, start_sec - float(video_time_offset or 0.0))
    video_end_sec = max(video_start_sec + 0.5, end_sec - float(video_time_offset or 0.0))
    has_lower_third = _detect_baked_lower_third(src_path, video_start_sec, video_end_sec)
    lift_margin_v = 760 if has_lower_third else None
    ass_path = build_animated_ass(
        transcript_path,
        start_sec,
        end_sec,
        clip_id,
        sample_style=sample_style,
        time_map=time_map,
        emphasis_words=emphasis_words,
        accent_color_hex=accent_color_hex,
        content_preset_key=preset_prof["key"] if preset_prof else None,
        words_override=proofread_words,
        speed_factor=speed_factor,
        out_rendered_words=rendered_words_out,
        out_profanity_windows=profanity_mute_windows,
        lift_margin_v=lift_margin_v,
    )
    out_path = settings.rendered_clips_dir / f"clip_{clip_id}.mp4"
    clean_path = settings.rendered_clips_dir / f"clip_{clip_id}_clean.mp4"
    cover_path = settings.rendered_clips_dir / f"clip_{clip_id}_cover.jpg"

    perms = plan.get("editing_permissions") or {}
    style_profile = plan.get("style_profile") or {}
    content_style = str(plan.get("content_style") or "podcast")

    # Mode Engine & Preset overrides on editing permissions
    allow_zoom_sfx = bool(perms.get("allow_zoom_sfx", True))
    allow_zooms = allow_zoom_sfx and (bool(mode_prof["enable_zooms"]) if mode_prof else True)
    allow_sfx = (
        allow_zoom_sfx
        and (bool(mode_prof["enable_sfx"]) if mode_prof else True)
        and (mood_prof["sfx_intensity"] != "none" if mood_prof else True)
    )
    allow_broll = bool(perms.get("allow_broll_overlays", True)) and (
        bool(mode_prof["enable_broll"]) if mode_prof else True
    )
    # In Growth Mode, B-roll is strictly limited to `viral` mode with a valid PEXELS_API_KEY
    # (and disabled in `story`, `clean_pro`, and `raw` modes)
    if is_growth_mode and mode_prof and mode_prof["key"] != "viral":
        allow_broll = False
    allow_popups = bool(perms.get("allow_broll_overlays", True)) and (
        (mode_prof["key"] != "raw") if mode_prof else True
    )
    allow_emojis = (
        bool(getattr(settings, "enable_floating_emojis", False))
        and bool(perms.get("allow_broll_overlays", True))
        and (bool(mode_prof.get("enable_emojis", False)) if mode_prof else False)
    )
    allow_cam_switch = (
        True
        if (preset_prof and preset_prof.get("prioritize_split_screen"))
        else (bool(perms.get("allow_camera_switching", True)) and bool(style_profile.get("allow_split_screen", True)))
    )
    allow_music = bool(perms.get("allow_background_music", True)) and (
        bool(mood_prof["allow_music"]) if mood_prof else True
    )

    # Remap all cue timestamps accurately onto the dead-air-tightened timeline!
    def _remap_cues(cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not time_map:
            return [dict(c) for c in cues]
        remapped: list[dict[str, Any]] = []
        for c in cues:
            cc = dict(c)
            nt = _remap_time(float(cc.get("at_sec", 0.0)), time_map)
            if nt is not None and 0.0 <= nt < max(0.5, duration - 0.4):
                cc["at_sec"] = round(nt, 3)
                remapped.append(cc)
        return remapped

    # Apply learned SampleStyleBlueprint + Mode Engine zoom/SFX/B-roll rules
    sample_wants_broll = bool(sample_style.get("uses_broll_overlays", True)) if sample_style else True
    sample_wants_popups = bool(sample_style.get("uses_logo_popups", True)) if sample_style else True
    if (not allow_zooms) or (sample_style and sample_style.get("zoom_intensity") == "none"):
        zoom_cues = []
    else:
        zoom_cues = _remap_cues(list(plan.get("zoom_cues") or []))
        if mode_prof:
            mz = float(mode_prof["max_zoom"])
            z_style = str(mode_prof["zoom_style"])
            for zc in zoom_cues:
                zc["scale"] = min(mz, float(zc.get("scale", mz)))
                if z_style in ("slow_push", "punch_in"):
                    zc["style"] = z_style

    sfx_cues = _remap_cues(list(plan.get("sfx_cues") or [])) if allow_sfx else []
    raw_broll_list = list(plan.get("broll_cues") or plan.get("broll_queries") or [])
    broll_cues = (
        _remap_cues(raw_broll_list)
        if (allow_broll and sample_wants_broll and (is_growth_mode or bool(style_profile.get("allow_fullscreen_broll", True))))
        else []
    )
    popup_cues = (
        _remap_cues(list(plan.get("popup_cues") or []))
        if (allow_popups and sample_wants_popups and bool(style_profile.get("allow_popups", True)))
        else []
    )

    # Mood Engine -> Music folder (`assets/music/<mood>/`) with automatic fallback to `assets/music/`
    if not allow_music:
        music_mood = "none"
        music_path = None
    elif mood_prof:
        music_mood = str(mood_prof["fallback_music_mood"])
        music_path = _pick_music_track(music_mood, channel_preset=mood_prof["music_subdir"])
    else:
        default_music = str(
            (legacy_ch_preset["default_music_mood"] if legacy_ch_preset else "")
            or style_profile.get("default_music")
            or "podcast_ambient"
        )
        require_bg_music = bool(plan.get("require_bg_music", False))
        music_mood = str(plan.get("music_mood") or default_music)
        if require_bg_music and music_mood == "none":
            music_mood = (
                legacy_ch_preset["default_music_mood"]
                if legacy_ch_preset
                else {"funny_comedy": "comedy_quirky", "livestream_gaming": "hype", "motivational_speech": "emotional"}.get(content_style, "podcast_ambient")
            )
        elif (not require_bg_music) and content_style in ("funny_comedy", "livestream_gaming") and music_mood == "podcast_ambient":
            music_mood = "none"
        music_subdir = legacy_ch_preset["music_subdir"] if legacy_ch_preset else None
        music_path = _pick_music_track(music_mood, channel_preset=music_subdir)

    # Mode Engine -> Top Hook Banner (saved as metadata & burned in Stage B so Fast Re-burn can edit it in ~2s!)
    hook_box_style = "none"
    top_hook_duration = 5.5
    top_hook_y_ratio = 0.115
    hook_txt = str(plan.get("hook_banner_text") or plan.get("hook_text") or plan.get("title") or "").strip()
    skip_default_hook_card = (
        bool(plan.get("no_clickbait", False))
        or bool(plan.get("requires_logo_or_watermark", False))
        or (mode_prof is not None and not bool(mode_prof["enable_hook_banner"]))
    )
    if sample_style and sample_style.get("uses_top_hook_box"):
        hook_box_style = str(sample_style.get("top_hook_box_style") or "white_box_black_text")
    elif (not skip_default_hook_card) and hook_txt and len(hook_txt) <= 72 and (allow_broll or (mode_prof and mode_prof["enable_hook_banner"])):
        hook_box_style = "dark_box_white_text"
        top_hook_duration = float(mode_prof["hook_banner_sec"]) if mode_prof else 3.5
        top_hook_y_ratio = 0.088
    else:
        hook_txt = ""

    # Prepare Stat Callouts (rendered for 2s above subtitle safe zone in `viral` mode or `value` preset!)
    prepared_stats: list[dict[str, Any]] = []
    allow_stats = (
        (mode_prof is not None and mode_prof["key"] == "viral")
        or (preset_prof is not None and preset_prof["key"] == "value")
    )
    if allow_stats and plan.get("stat_callouts"):
        for sc in _remap_cues(list(plan.get("stat_callouts") or []))[:3]:
            st_text = str(sc.get("text") or "").strip()
            if not st_text:
                continue
            sp = _prerender_stat_callout(st_text, str(sc.get("subtext") or ""), accent_color_hex=accent_color_hex)
            if sp is not None:
                st_at = float(sc.get("at_sec", 0.0))
                st_dur = float(np.clip(float(sc.get("duration_sec", 2.0)), 1.2, 2.8))
                prepared_stats.append({
                    "at_sec": st_at,
                    "end_sec": min(duration - 0.5, st_at + st_dur),
                    "bgr": sp[0],
                    "alpha": sp[1],
                })

    # Mode Engine -> Dynamic Zoom Beats (viral: 1.12x every ~6s; clean_pro: subtle 1.06x; story: slow climax push; raw: none)
    if allow_zooms:
        if mode_prof and float(mode_prof["auto_zoom_interval"]) > 0.0 and duration >= 14.0:
            interval = float(mode_prof["auto_zoom_interval"])
            target_scale = float(mode_prof["max_zoom"])
            z_style = str(mode_prof["zoom_style"])
            cursor_z = min(5.5, interval * 0.85)
            while cursor_z <= (duration - 3.0):
                if not any(abs(float(z.get("at_sec", -99.0)) - cursor_z) < (interval * 0.65) for z in zoom_cues):
                    zoom_cues.append({
                        "at_sec": round(cursor_z, 2),
                        "scale": target_scale,
                        "duration_sec": 3.2 if z_style == "slow_push" else 2.2,
                        "style": z_style,
                    })
                cursor_z += interval
            zoom_cues.sort(key=lambda x: float(x.get("at_sec", 0.0)))
        elif (not mode_prof) and is_growth_mode and duration >= 14.0:
            cursor_z = 5.5
            while cursor_z <= (duration - 3.0):
                if not any(abs(float(z.get("at_sec", -99.0)) - cursor_z) < 4.2 for z in zoom_cues):
                    zoom_cues.append({"at_sec": round(cursor_z, 2), "scale": 1.12, "duration_sec": 2.2, "style": "punch_in"})
                cursor_z += 6.2
            zoom_cues.sort(key=lambda x: float(x.get("at_sec", 0.0)))
        elif (not mode_prof) and duration >= 32.0 and len(zoom_cues) < 2:
            mid_t = round(duration * 0.45, 2)
            if not any(abs(float(z.get("at_sec", 0.0)) - mid_t) < 6.0 for z in zoom_cues):
                zoom_cues.append({"at_sec": mid_t, "scale": 1.06, "duration_sec": 3.5, "style": "slow_push"})

    # Fetch contextual B-roll (ONLY Pexels HD vertical video when PEXELS_API_KEY is set — zero random photo fallback!)
    prepared_brolls = prepare_broll_overlays(broll_cues) if (allow_broll and broll_cues) else []
    prepared_popups = prepare_popup_overlays(popup_cues) if (allow_popups and popup_cues) else []

    # Layer subtle Mood/Mode-aware SFX (-14.5 to -18 dB): whoosh on hook/B-roll/stitch, soft pop on key zoom beats
    if allow_sfx and stitch_at_sec is not None and stitch_at_sec > 1.0:
        sfx_cues.append({"at_sec": round(max(0.0, stitch_at_sec - 0.08), 2), "sfx": "swoosh_soft", "volume_db": -15.5})
    if allow_sfx and is_growth_mode:
        base_sfx_db = float(mood_prof["sfx_db"]) if mood_prof else -16.0
        mode_key = mode_prof["key"] if mode_prof else "viral"
        if hook_txt and hook_box_style != "none" and not any(float(s.get("at_sec", 99.0)) < 1.0 for s in sfx_cues):
            sfx_cues.append({"at_sec": 0.05, "sfx": "whoosh", "volume_db": base_sfx_db})
        for br in prepared_brolls[:2]:
            bt = float(br.get("at_sec", 0.0))
            if bt >= 2.0 and not any(abs(float(s.get("at_sec", -99.0)) - bt) < 2.5 for s in sfx_cues):
                sfx_cues.append({"at_sec": round(bt, 2), "sfx": "swoosh_soft", "volume_db": base_sfx_db})
        if mode_key == "viral":
            for zc in zoom_cues[:3]:
                zt = float(zc.get("at_sec", 0.0))
                if zt >= 4.0 and not any(abs(float(s.get("at_sec", -99.0)) - zt) < 4.5 for s in sfx_cues):
                    sfx_cues.append({"at_sec": round(zt, 2), "sfx": "pop", "volume_db": min(-15.0, base_sfx_db - 0.5)})

    # Discover campaign brand logo/watermark & photos (from Drive/Dropbox Content Vault OR dedicated brand assets folder)
    camp_id_for_assets = plan.get("campaign_id")
    folder_assets = find_campaign_folder_assets(src_path, campaign_id=camp_id_for_assets)
    corner_logo_overlay = None
    logo_position = str(plan.get("logo_position") or "top_right")
    brand_logo_path = plan.get("brand_logo_path") or folder_assets.get("logo_path")
    if brand_logo_path:
        # Slightly larger (up to 195x135) when explicitly required as a campaign watermark so it's unmistakable
        is_req_wm = bool(plan.get("requires_logo_or_watermark", False))
        corner_logo_overlay = _prerender_corner_logo(
            brand_logo_path,
            max_w=195 if is_req_wm else 165,
            max_h=135 if is_req_wm else 110,
        )

    # If the campaign Drive folder included real photos (photos/) and B-roll is allowed,
    # prefer those authentic campaign photos for B-roll cutaways when stock B-roll is empty!
    if allow_broll and folder_assets.get("photo_paths") and not prepared_brolls and duration >= 18.0:
        for idx_ph, ph_path in enumerate(folder_assets["photo_paths"][:2]):
            ph_img = cv2.imread(str(ph_path))
            if ph_img is not None and ph_img.size > 0:
                at_t = round(duration * (0.28 + idx_ph * 0.36), 2)
                prepared_brolls.append({
                    "at_sec": at_t,
                    "end_sec": min(duration - 1.5, at_t + 2.4),
                    "style": "fullscreen",
                    "image_bgr": ph_img,
                })

    # Prepare occasional full-color caption emoji pop-ins (tasteful: max 4 per clip, spaced >=7.5s, synced to safe zone)
    caption_margin_v = 590
    if sample_style:
        _cpos = str(sample_style.get("caption_position") or "bottom").lower()
        caption_margin_v = 800 if _cpos == "middle" else 1020 if _cpos == "upper_middle" else 590
    prepared_emojis: list[dict[str, Any]] = []
    if allow_emojis:
        min_emoji_start = max(3.6, top_hook_duration + 0.3) if hook_box_style != "none" else 2.2
        for ec in extract_caption_emoji_cues(
            transcript_path, start_sec, end_sec, max_emojis=3, min_gap_sec=9.0, content_style=content_style, time_map=time_map
        ):
            if float(ec.get("at_sec", 0.0)) < min_emoji_start:
                continue
            sprite = _prerender_emoji_sprite(ec["emoji"])
            if sprite is not None:
                prepared_emojis.append({**ec, "bgr": sprite[0], "alpha": sprite[1]})

    # Keep SFX clean & non-intrusive (-14.5 to -18 dB relative to voice)
    max_sfx = int(mode_prof["max_sfx"]) if mode_prof else (5 if is_growth_mode else int(style_profile.get("max_sfx", 2)))
    sfx_db_cap = float(mood_prof["sfx_db"]) if mood_prof else (-14.5 if is_growth_mode else float(style_profile.get("sfx_db", -12.5)))
    sfx_min_gap = 4.0 if is_growth_mode else 10.0
    available_sfx = [p.stem.lower() for p in sorted(settings.sfx_dir.glob("*.wav"))] if settings.sfx_dir.exists() else []
    if allow_sfx and max_sfx > 0:
        cleaned_sfx: list[dict[str, Any]] = []
        used_names: set[str] = set()
        for s in sorted(sfx_cues, key=lambda x: float(x.get("at_sec", 0.0))):
            st = float(s.get("at_sec", 0.0))
            if not cleaned_sfx or (st - float(cleaned_sfx[-1]["at_sec"])) >= sfx_min_gap:
                chosen = str(s.get("sfx", "pop")).lower()
                if (not is_growth_mode) and chosen in used_names:
                    alternatives = [n for n in available_sfx if n not in used_names]
                    if alternatives:
                        chosen = alternatives[(clip_id + len(cleaned_sfx)) % len(alternatives)]
                used_names.add(chosen)
                cleaned_sfx.append({
                    "at_sec": st,
                    "sfx": chosen,
                    "volume_db": float(np.clip(float(s.get("volume_db", sfx_db_cap)), -18.0, sfx_db_cap)),
                })
            if len(cleaned_sfx) >= max_sfx:
                break
        sfx_cues = cleaned_sfx
    else:
        sfx_cues = []

    # 1. Compute active speaker track (histogram scene cuts + MediaPipe lip-sync + wide-frame fallback)
    speech_intervals: list[tuple[float, float]] = []
    if tr_file.exists():
        try:
            import json as _json
            for w in (_json.loads(tr_file.read_text(encoding="utf-8")).get("words") or []):
                ws, we = float(w.get("start", 0.0)), float(w.get("end", 0.0))
                if we > start_sec and ws < end_sec:
                    speech_intervals.append((max(0.0, ws - start_sec), min(orig_duration, we - start_sec)))
        except Exception:
            pass

    def _ft_progress(ft_pct: float, ft_detail: str) -> None:
        if on_stage_progress:
            on_stage_progress("face_track", ft_pct, ft_detail)
        if on_progress:
            on_progress(2.0 + (ft_pct / 100.0) * 18.0, ft_detail)

    _ft_progress(1.0, "Tracking faces & lip-sync (YuNet + MediaPipe)...")
    tracker = ActiveSpeakerTracker(
        allow_camera_switching=allow_cam_switch,
        forbid_blurred_bg=bool(plan.get("forbid_blurred_bg", False)),
        prefer_split_screen=bool(
            (preset_prof and preset_prof.get("prioritize_split_screen"))
            or (mode_prof and mode_prof["key"] == "clean_pro")
            or True
        ),
    )
    video_start_sec = max(0.0, start_sec - float(video_time_offset or 0.0))
    video_end_sec = max(video_start_sec + 0.5, end_sec - float(video_time_offset or 0.0))
    track, fps, _w, _h = tracker.compute_crop_track(
        src_path,
        video_start_sec,
        video_end_sec,
        speech_intervals=speech_intervals or None,
        on_progress=_ft_progress,
    )
    if on_stage_progress:
        on_stage_progress("render", 2.0, f"Encoding 9:16 video ({len(track)} frames)...")
    if on_progress:
        on_progress(20.0, f"Encoding 9:16 video ({len(track)} frames)...")

    encoder = detect_video_encoder()
    out_w = settings.output_width
    out_h = settings.output_height

    # 2. Stage A FFmpeg command -> renders clean pre-burn video (`clip_{id}_clean.mp4`)
    #    with color grade, vignette, broadcast mastered audio + ducked music + SFX (NO subs/banner yet!)
    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-ss",
        f"{video_start_sec:.3f}",
        "-t",
        f"{orig_duration:.3f}",
        "-i",
        str(src_path),
    ]

    input_idx = 2
    music_idx: int | None = None
    if music_path is not None:
        cmd.extend(["-stream_loop", "-1", "-t", f"{duration:.3f}", "-i", str(music_path)])
        music_idx = input_idx
        input_idx += 1

    valid_sfx: list[tuple[int, float, float]] = []
    for cue in sfx_cues:
        sfx_name = str(cue.get("sfx", "pop")).lower()
        sfx_file = settings.sfx_dir / f"{sfx_name}.wav"
        if sfx_file.exists():
            cmd.extend(["-i", str(sfx_file)])
            valid_sfx.append((input_idx, float(cue.get("at_sec", 0.0)), float(cue.get("volume_db", settings.sfx_volume_db))))
            input_idx += 1

    # 3. Filter complex: Mood Engine color grade (eq + vignette) + sharp + optional subtle speed
    #    + broadcast voice chain (80Hz highpass + light compression + loudnorm I=-14:TP=-1.5:LRA=11)
    #    + 15ms jump-cut crossfades & 150ms multi-segment stitch crossfade + ducked music + SFX
    filter_parts: list[str] = []
    eq_clause = str(
        (mood_prof["eq_filter"] if mood_prof else "")
        or (legacy_ch_preset["eq_filter"] if legacy_ch_preset else "")
        or "eq=contrast=1.04:saturation=1.07:brightness=0.01"
    )
    vig_raw = str(
        (mood_prof["vignette_filter"] if mood_prof else "")
        or (legacy_ch_preset["vignette_filter"] if legacy_ch_preset else "")
    )
    vignette_clause = f",{vig_raw}" if (vig_raw and framing_mode == "vertical_9_16") else ""
    v_speed_clause = f",setpts=PTS/{speed_factor:.4f}" if speed_factor > 1.001 else ""
    a_speed_clause = f",atempo={speed_factor:.4f}" if speed_factor > 1.001 else ""

    filter_parts.append(
        f"[0:v]{eq_clause}{vignette_clause},"
        f"unsharp=3:3:0.35:3:3:0.0{v_speed_clause}[vout]"
    )

    # Broadcast speech chain with drift-free 15ms jump-cut crossfades AND 150ms multi-segment stitch crossfade!
    fade_out_start = max(0.2, (duration / speed_factor) - 0.25)
    if time_map:
        xf_list: list[float] = []
        for si, (os_t, oe_t, _ns_t, req_xf) in enumerate(time_map):
            is_last = si == len(time_map) - 1
            seg_dur = oe_t - os_t
            next_dur = (time_map[si + 1][1] - time_map[si + 1][0]) if not is_last else 0.0
            max_safe_xf = min(req_xf, seg_dur * 0.35, next_dur * 0.35) if not is_last else 0.0
            xf_d = max(0.005, round(max_safe_xf, 3)) if not is_last else 0.0
            xf_list.append(xf_d)
            trim_end = min(orig_duration, oe_t + (xf_d if not is_last else 0.0))
            filter_parts.append(
                f"[1:a]atrim=start={os_t:.3f}:end={trim_end:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[aseg_{si}]"
            )
        prev_lbl = "[aseg_0]"
        for si in range(1, len(time_map)):
            out_lbl = "[voice_cut]" if si == len(time_map) - 1 else f"[axf_{si}]"
            filter_parts.append(f"{prev_lbl}[aseg_{si}]acrossfade=d={xf_list[si - 1]:.3f}:c1=tri:c2=tri{out_lbl}")
            prev_lbl = out_lbl
        voice_in_label = "[voice_cut]"
    else:
        voice_in_label = "[1:a]"

    # Optional heavy-profanity 250ms audio dip/mute guard (Shorts & TikTok reach protection)
    profanity_dip_clause = ""
    if bool(getattr(settings, "censor_heavy_profanity", True)) and profanity_mute_windows:
        # Merge overlapping windows and build FFmpeg volume=0 enable expressions
        profanity_mute_windows.sort()
        merged_pw: list[tuple[float, float]] = [profanity_mute_windows[0]]
        for ps, pe in profanity_mute_windows[1:]:
            ls, le = merged_pw[-1]
            if ps <= le + 0.08:
                merged_pw[-1] = (ls, max(le, pe))
            else:
                merged_pw.append((ps, pe))
        between_terms = "+".join(f"between(t,{ps:.3f},{pe:.3f})" for ps, pe in merged_pw[:12])
        profanity_dip_clause = f",volume=enable='{between_terms}':volume=0"

    filter_parts.append(
        f"{voice_in_label}aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
        "highpass=f=80,"
        "equalizer=f=3200:t=q:w=1.2:g=2.2,"
        "acompressor=threshold=-20dB:ratio=2.6:attack=15:release=140:makeup=2,"
        f"loudnorm=I=-14:TP=-1.5:LRA=11{a_speed_clause}{profanity_dip_clause},"
        f"afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_start:.3f}:d=0.22[voice_raw]"
    )

    mix_inputs: list[str] = []
    if music_idx is not None:
        # Per-mood auto-ducked background music bed (dark=-23dB, hype=-22dB, clean=-25dB, curious=-24dB)
        effective_music_db = (
            float(mood_prof["music_db"])
            if mood_prof
            else (-24.0 if (legacy_ch_preset or is_growth_mode) else settings.music_volume_db)
        )
        filter_parts.append("[voice_raw]asplit=2[voice_main][voice_sc]")
        filter_parts.append(
            f"[{music_idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={effective_music_db}dB[music_lvl]"
        )
        filter_parts.append(
            "[music_lvl][voice_sc]sidechaincompress=threshold=0.03:ratio=5:attack=25:release=280[music_ducked]"
        )
        mix_inputs.extend(["[voice_main]", "[music_ducked]"])
    else:
        mix_inputs.append("[voice_raw]")

    for idx_in, (stream_i, at_sec, vol_db) in enumerate(valid_sfx):
        delay_ms = max(0, int(round((at_sec / speed_factor) * 1000)))
        label = f"sfx_{idx_in}"
        filter_parts.append(
            f"[{stream_i}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={vol_db}dB,adelay={delay_ms}|{delay_ms}[{label}]"
        )
        mix_inputs.append(f"[{label}]")

    if len(mix_inputs) > 1:
        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0[aout]"
        )
    else:
        filter_parts.append(f"{mix_inputs[0]}anull[aout]")

    cmd.extend(["-filter_complex", ";".join(filter_parts)])
    cmd.extend(["-map", "[vout]", "-map", "[aout]"])

    if encoder == "h264_nvenc":
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "22", "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"])

    cmd.extend(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(clean_path)])

    # 4. Pipe cropped & zoomed frames into FFmpeg (drain stderr in a thread to avoid pipe deadlock)
    import threading

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        if proc.stderr:
            stderr_chunks.append(proc.stderr.read())

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    cap = cv2.VideoCapture(str(src_path))
    start_frame = int(round(video_start_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Build exact list of kept frame indices + locate 150ms visual cross-dissolve boundary for multi-segment stitch!
    stitch_frame_idx: int | None = None
    if time_map:
        kept_indices: list[int] = []
        for os_t, oe_t, _ns_t, req_xf in time_map:
            f0 = max(0, int(round(os_t * fps)))
            f1 = min(len(track), int(round(oe_t * fps)))
            kept_indices.extend(range(f0, f1))
            if req_xf >= 0.10 and stitch_frame_idx is None:
                stitch_frame_idx = len(kept_indices)
        if not kept_indices:
            kept_indices = list(range(len(track)))
    else:
        kept_indices = list(range(len(track)))

    total_frames = max(1, len(kept_indices))

    # Selective-window "Depth Layering (Text Behind Speaker)" validation (ONLY checks 3 frames per beat; never segments full clip!)
    cand_depth_beats = resolve_depth_beats_for_clip(
        plan,
        duration_sec=duration,
        mode_key=(mode_prof["key"] if mode_prof else None),
        accent_color_hex=accent_color_hex,
    )
    if time_map and cand_depth_beats:
        for db_item in cand_depth_beats:
            if not db_item.get("is_opening"):
                remapped_at = _remap_time(float(db_item["at_sec"]), time_map)
                db_item["at_sec"] = round(max(0.2, min(duration - 2.2, remapped_at)), 2)
                db_item["end_sec"] = round(min(duration - 0.25, db_item["at_sec"] + float(db_item["duration_sec"])), 2)

    broll_windows = [(float(br["at_sec"]), float(br["end_sec"])) for br in prepared_brolls]
    validated_depth_beats, depth_segmenter = prepare_validated_depth_beats(
        src_path=src_path,
        start_frame=start_frame,
        kept_indices=kept_indices,
        track=track,
        fps=fps,
        out_w=out_w,
        out_h=out_h,
        framing_mode=framing_mode,
        candidate_beats=cand_depth_beats,
        crop_fn=_crop_frame_9_16,
        zoom_cues=zoom_cues,
        eval_zoom_fn=evaluate_zoom_factor,
        broll_windows=broll_windows,
    )
    # If an opening depth beat (0.2s-3.0s) passed geometry guard, let it own the opening cleanly instead of overlapping a floating hook box!
    if any(b.get("is_opening") for b in validated_depth_beats):
        hook_box_style = "none"

    scrim_start_y, scrim_scale_u16 = _build_bottom_caption_scrim(out_w, out_h)
    best_cover_score = -1.0
    best_cover_frame: np.ndarray | None = None
    stitch_prev_frame: np.ndarray | None = None
    stitch_xf_frames = max(3, int(round(0.15 * fps)))
    aborted = False
    try:
        assert proc.stdin is not None
        last_read_idx = -1
        for out_idx, src_rel_idx in enumerate(kept_indices):
            if should_abort and (out_idx % 10 == 0) and should_abort():
                aborted = True
                break
            if src_rel_idx != last_read_idx + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + src_rel_idx)
            ok, frame = cap.read()
            last_read_idx = src_rel_idx
            if not ok:
                break
            fc = track[min(src_rel_idx, len(track) - 1)]
            t_rel = out_idx / fps
            zoom = evaluate_zoom_factor(t_rel, zoom_cues)
            wm_top_y = 175
            if framing_mode in ("square_black_bars", "widescreen_black_bars"):
                out_frame, box_top_y, _box_h = _crop_frame_letterbox_black(
                    frame, fc.center_x, fc.center_y, zoom, out_w, out_h, square=(framing_mode == "square_black_bars")
                )
                wm_top_y = box_top_y + 24
            elif fc.mode in ("wide_blur", "wide_black"):
                out_frame = _crop_frame_wide_blur(frame, out_w, out_h, blur_bg=(fc.mode == "wide_blur"))
            elif fc.mode == "split":
                out_frame = _crop_frame_split_9_16(
                    frame, fc.center_x, fc.center_y, fc.secondary_x, fc.secondary_y, zoom, out_w, out_h
                )
            else:
                out_frame = _crop_frame_9_16(frame, fc.center_x, fc.center_y, zoom, out_w, out_h)

            # Smooth 150ms visual cross-dissolve across multi-segment stitch boundary!
            if stitch_frame_idx is not None:
                if out_idx == stitch_frame_idx - 1:
                    stitch_prev_frame = out_frame.copy()
                elif stitch_prev_frame is not None and stitch_frame_idx <= out_idx < (stitch_frame_idx + stitch_xf_frames):
                    blend_a = (out_idx - stitch_frame_idx + 1) / float(stitch_xf_frames + 1)
                    out_frame = cv2.addWeighted(out_frame, blend_a, stitch_prev_frame, 1.0 - blend_a, 0.0)

            # Composite contextual B-roll (moving Pexels video frame OR Ken Burns photo)
            broll_active = False
            for br in prepared_brolls:
                if br["at_sec"] <= t_rel <= br["end_sec"]:
                    br_prog = (t_rel - br["at_sec"]) / max(0.1, br["end_sec"] - br["at_sec"])
                    v_frames = br.get("video_frames")
                    if v_frames:
                        v_idx = int((t_rel - br["at_sec"]) * fps) % len(v_frames)
                        br_img = v_frames[v_idx]
                    else:
                        br_img = br["image_bgr"]
                    out_frame = _apply_broll_overlay(
                        out_frame, br_img, br_prog, br["style"], face_center_y=fc.center_y
                    )
                    broll_active = True
                    break

            # Selective Depth Layering (Text Behind Speaker): ONLY segments frames inside validated beat windows!
            if (
                depth_segmenter is not None
                and validated_depth_beats
                and not broll_active
                and framing_mode == "vertical_9_16"
                and fc.mode == "single"
            ):
                for db_b in validated_depth_beats:
                    if db_b["f_start"] <= out_idx <= db_b["f_end"]:
                        if out_idx == db_b["f_start"]:
                            depth_segmenter.reset_temporal()
                        fg_alpha = depth_segmenter.segment_mask(out_frame, smooth_temporal=True)
                        if fg_alpha is not None:
                            out_frame = composite_depth_frame(
                                out_frame,
                                fg_alpha,
                                db_b["text_bgr"],
                                db_b["text_alpha"],
                                elapsed_sec=max(0.0, t_rel - float(db_b["at_sec"])),
                                beat_duration_sec=max(0.5, float(db_b["duration_sec"])),
                            )
                        break

            # Composite tasteful brand/topic pop-up badge (only when no B-roll is overlapping)
            if not broll_active:
                for pp in prepared_popups:
                    if pp["at_sec"] <= t_rel <= pp["end_sec"]:
                        pp_prog = (t_rel - pp["at_sec"]) / max(0.1, pp["end_sec"] - pp["at_sec"])
                        out_frame = _apply_popup_badge(out_frame, pp["label"], pp["icon_img"], pp_prog)
                        break

            # Composite minimal high-contrast Stat Callout above subtitle safe zone (viral & value modes)
            if not broll_active and prepared_stats:
                for stc in prepared_stats:
                    if stc["at_sec"] <= t_rel <= stc["end_sec"]:
                        st_prog = (t_rel - stc["at_sec"]) / max(0.1, stc["end_sec"] - stc["at_sec"])
                        out_frame = _apply_stat_callout(out_frame, stc["bgr"], stc["alpha"], st_prog)
                        break

            # Fast integer-math bottom gradient scrim behind caption zone (skip in pure black-bar mode!)
            if framing_mode not in ("square_black_bars", "widescreen_black_bars"):
                out_frame[scrim_start_y:, :] = (
                    (out_frame[scrim_start_y:, :].astype(np.uint16) * scrim_scale_u16) >> 8
                ).astype(np.uint8)

            # Small campaign brand logo/watermark in universal corner safe zone
            if corner_logo_overlay is not None:
                out_frame = _apply_corner_logo(
                    out_frame,
                    corner_logo_overlay[0],
                    corner_logo_overlay[1],
                    opacity=0.88,
                    position=logo_position,
                    top_safe_y=wm_top_y,
                )

            # Capture sharpest clean speaker frame in 10%-35% window as custom cover/thumbnail!
            if not broll_active and (out_idx % 12 == 0) and (0.10 <= (out_idx / total_frames) <= 0.35):
                gray_sm = cv2.cvtColor(cv2.resize(out_frame, (270, 480)), cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray_sm, cv2.CV_64F).var())
                if sharp > best_cover_score:
                    best_cover_score = sharp
                    best_cover_frame = out_frame.copy()

            # Tasteful occasional full-color caption emoji pop-in above active subtitle line
            if not broll_active and prepared_emojis:
                for em in prepared_emojis:
                    if em["at_sec"] <= t_rel <= em["end_sec"]:
                        em_prog = (t_rel - em["at_sec"]) / max(0.1, em["end_sec"] - em["at_sec"])
                        out_frame = _apply_caption_emoji(
                            out_frame, em["bgr"], em["alpha"], em_prog, caption_margin_v=caption_margin_v
                        )
                        break

            # Ultra-thin 4px top retention progress bar (0% -> 100%) in channel accent color
            _apply_retention_progress_bar(out_frame, (out_idx + 1) / total_frames, accent_bgr=accent_bgr)

            proc.stdin.write(out_frame.tobytes())
            if (out_idx % 15 == 0 or out_idx == total_frames - 1):
                r_pct = ((out_idx + 1) / total_frames) * 86.0
                if on_stage_progress:
                    on_stage_progress("render", min(86.0, r_pct), f"Frame {out_idx + 1}/{total_frames} ({encoder})")
                if on_progress:
                    on_progress(min(86.0, 20.0 + r_pct * 0.76), f"Frame {out_idx + 1} / {total_frames} ({encoder})")
        try:
            proc.stdin.close()
        except Exception:
            pass
    except BrokenPipeError:
        pass
    finally:
        cap.release()
        if depth_segmenter is not None:
            depth_segmenter.close()
        if best_cover_frame is not None and not aborted:
            try:
                cv2.imwrite(str(cover_path), best_cover_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            except Exception:
                pass

    if aborted:
        try:
            proc.terminate()
            proc.wait(timeout=4.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        err_thread.join(timeout=2.0)
        clean_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)
        raise RenderAbortedError("Render paused or deleted by user")

    if on_stage_progress:
        on_stage_progress("render", 88.0, "Finalizing clean master & burning captions...")
    if on_progress:
        on_progress(88.0, "Finalizing clean master & burning captions...")
    ret = proc.wait()
    err_thread.join(timeout=5.0)
    stderr_bytes = b"".join(stderr_chunks)
    if ret != 0:
        clean_path.unlink(missing_ok=True)
        err_msg = stderr_bytes.decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"FFmpeg clean render failed (code {ret}, encoder={encoder}): {err_msg}")

    # 5. Stage B: Burn top hook banner + .ass subtitles onto cached `clean_path` -> `out_path` (~2s on NVENC!)
    burn_overlays_onto_clean_clip(
        clip_id=clip_id,
        clean_video_path=clean_path,
        ass_path=ass_path,
        out_path=out_path,
        hook_banner_text=hook_txt,
        hook_box_style=hook_box_style,
        hook_duration=top_hook_duration,
        hook_y_ratio=top_hook_y_ratio,
        accent_color_hex=accent_color_hex,
    )

    # Persist fast re-burn & depth metadata directly into `plan` so Review Queue inline edits work instantly!
    plan["clean_path"] = str(clean_path)
    plan["rendered_words"] = rendered_words_out
    plan["hook_banner_text"] = hook_txt
    plan["hook_box_style"] = hook_box_style
    plan["hook_banner_duration"] = top_hook_duration
    plan["hook_banner_y_ratio"] = top_hook_y_ratio
    plan["rendered_duration_sec"] = round(duration / speed_factor, 2)
    plan["depth_beats_applied"] = len(validated_depth_beats)
    plan["depth_beats_applied_texts"] = [str(b["text"]) for b in validated_depth_beats]

    if on_stage_progress:
        on_stage_progress("render", 100.0, "Render complete")
    if on_progress:
        on_progress(100.0, "Render complete")
    return out_path, ass_path
