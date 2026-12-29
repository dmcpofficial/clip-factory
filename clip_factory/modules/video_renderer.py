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
from modules.speaker_tracker import ActiveSpeakerTracker, evaluate_zoom_factor
from modules.subtitle_builder import build_animated_ass, extract_caption_emoji_cues


class RenderAbortedError(Exception):
    """Raised when an active FFmpeg render is paused or deleted by the user."""


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a Windows or POSIX path for FFmpeg's ass/subtitles filter."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", r"\:")
    s = s.replace("'", r"\'")
    return s


def _pick_music_track(mood: str) -> Path | None:
    if mood == "none" or not settings.music_dir.exists():
        return None
    candidates = [
        p
        for p in settings.music_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".m4a", ".ogg")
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
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Pre-render a crisp viral top hook text box (e.g. white rounded per-line card with bold black
    Montserrat text, matching top Content Rewards sample Shorts) using Pillow.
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
        bg_rgba = (18, 22, 32, 238) if is_dark else (255, 255, 255, 246)
        fg_rgba = (248, 250, 252, 255) if is_dark else (15, 18, 24, 255)

        pad_x = 26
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
        total_w = min(out_w - 80, max_tw + pad_x * 2 + 20)
        total_h = len(lines) * row_h + (len(lines) - 1) * line_gap + 16

        img = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        cur_y = 8
        for ln, (tw, th) in zip(lines, line_sizes):
            bw = min(total_w - 8, tw + pad_x * 2)
            bx0 = (total_w - bw) // 2
            bx1 = bx0 + bw
            by0 = cur_y
            by1 = cur_y + row_h
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=14, fill=bg_rgba)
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

    # Position cleanly centered directly above the .ass caption line (never colliding with text)
    x0 = max(12, min(out_w - sw - 12, (out_w - sw) // 2))
    caption_top_y = out_h - caption_margin_v - 98
    y0 = max(140, min(out_h - sh - 140, caption_top_y - sh - 14 + y_float))

    result = base_frame.copy()
    roi = result[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32)
    a = np.clip(s_alpha * float(alpha_mult), 0.0, 1.0)
    result[y0 : y0 + sh, x0 : x0 + sw] = (s_bgr.astype(np.float32) * a + roi * (1.0 - a)).astype(np.uint8)
    return result


def _build_bottom_caption_scrim(out_w: int, out_h: int) -> tuple[int, np.ndarray]:
    """
    Precompute a lightweight smooth dark gradient for the bottom 28% of the frame
    so animated captions stay razor-sharp even over bright white shirts or backgrounds.
    Returns (start_y, inv_alpha_multiplier_float32) where pixel_out = pixel * inv_alpha.
    """
    scrim_h = int(out_h * 0.28)
    start_y = out_h - scrim_h
    ramp = np.linspace(0.0, 0.42, scrim_h, dtype=np.float32) ** 1.35
    inv_mult = (1.0 - ramp).reshape(scrim_h, 1, 1)
    return start_y, inv_mult


def _apply_retention_progress_bar(frame: np.ndarray, progress: float) -> None:
    """Draw an ultra-thin 4px retention progress bar along the very top edge (in-place, zero allocation)."""
    out_w = frame.shape[1]
    bar_h = 4
    fill_w = max(1, min(out_w, int(round(out_w * float(np.clip(progress, 0.0, 1.0))))))
    # Subtle dark track + vibrant gold/amber fill (BGR: 0, 215, 255)
    frame[0:bar_h, :] = (frame[0:bar_h, :].astype(np.float32) * 0.45).astype(np.uint8)
    frame[0:bar_h, 0:fill_w] = (35, 210, 255)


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


def render_clip(
    *,
    clip_id: int,
    source_video_path: str | Path,
    transcript_path: str | Path,
    start_sec: float,
    end_sec: float,
    plan: dict[str, Any],
    on_progress: Callable[[float, str], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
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

    duration = max(1.0, end_sec - start_sec)
    sample_style = plan.get("sample_style") if isinstance(plan.get("sample_style"), dict) else None
    ass_path = build_animated_ass(transcript_path, start_sec, end_sec, clip_id, sample_style=sample_style)
    out_path = settings.rendered_clips_dir / f"clip_{clip_id}.mp4"

    perms = plan.get("editing_permissions") or {}
    style_profile = plan.get("style_profile") or {}
    content_style = str(plan.get("content_style") or "podcast")

    allow_zoom_sfx = bool(perms.get("allow_zoom_sfx", True))
    allow_broll = bool(perms.get("allow_broll_overlays", True))
    allow_cam_switch = bool(perms.get("allow_camera_switching", True)) and bool(
        style_profile.get("allow_split_screen", True)
    )
    allow_music = bool(perms.get("allow_background_music", True))

    # Apply learned SampleStyleBlueprint preferences (campaign rules always take priority!)
    sample_wants_broll = bool(sample_style.get("uses_broll_overlays", True)) if sample_style else True
    sample_wants_popups = bool(sample_style.get("uses_logo_popups", True)) if sample_style else True
    if sample_style and sample_style.get("zoom_intensity") == "none":
        zoom_cues = []
    else:
        zoom_cues = list(plan.get("zoom_cues") or []) if allow_zoom_sfx else []

    sfx_cues = list(plan.get("sfx_cues") or []) if allow_zoom_sfx else []
    broll_cues = (
        list(plan.get("broll_cues") or [])
        if (allow_broll and sample_wants_broll and bool(style_profile.get("allow_fullscreen_broll", True)))
        else []
    )
    popup_cues = (
        list(plan.get("popup_cues") or [])
        if (allow_broll and sample_wants_popups and bool(style_profile.get("allow_popups", True)))
        else []
    )
    default_music = str(style_profile.get("default_music") or "podcast_ambient")
    music_mood = str(plan.get("music_mood") or default_music) if allow_music else "none"
    if content_style in ("funny_comedy", "livestream_gaming") and music_mood == "podcast_ambient":
        music_mood = "none"
    music_path = _pick_music_track(music_mood) if allow_music else None

    # Pre-render top hook text box:
    # 1) If SampleStyleBlueprint specifies a top hook box, replicate its exact style (5.5s).
    # 2) Otherwise, if overlays are allowed, add a sleek 3.2s dark-glass retention context card
    #    at the top safe zone to ground scrolling viewers immediately (Hormozi/OpusClip pattern).
    top_hook_overlay = None
    top_hook_duration = 5.5
    top_hook_y_ratio = 0.115
    hook_txt = str(plan.get("hook_text") or plan.get("title") or "").strip()
    if sample_style and sample_style.get("uses_top_hook_box"):
        box_style = str(sample_style.get("top_hook_box_style") or "white_box_black_text")
        top_hook_overlay = _prerender_top_hook_overlay(hook_txt, box_style, settings.output_width)
    elif allow_broll and hook_txt and len(hook_txt) <= 72:
        top_hook_overlay = _prerender_top_hook_overlay(hook_txt, "dark_box_white_text", settings.output_width)
        top_hook_duration = 3.2
        top_hook_y_ratio = 0.085

    # Ali Abdaal attention-reset pacing: if zooms are allowed and a 32s+ clip has <2 zoom cues,
    # inject a gentle face-safe 1.06x slow push mid-clip so talking-head shots never feel static.
    if allow_zoom_sfx and duration >= 32.0 and len(zoom_cues) < 2:
        mid_t = round(duration * 0.45, 2)
        if not any(abs(float(z.get("at_sec", 0.0)) - mid_t) < 6.0 for z in zoom_cues):
            zoom_cues.append({"at_sec": mid_t, "scale": 1.06, "duration_sec": 3.5, "style": "slow_push"})

    # Fetch contextual B-roll images & brand/topic pop-up logos if allowed & planned
    prepared_brolls = prepare_broll_overlays(broll_cues) if broll_cues else []
    prepared_popups = prepare_popup_overlays(popup_cues) if popup_cues else []

    # Prepare occasional full-color caption emoji pop-ins (tasteful: max 4 per clip, spaced >=7.5s)
    caption_margin_v = 420
    if sample_style:
        _cpos = str(sample_style.get("caption_position") or "bottom").lower()
        caption_margin_v = 760 if _cpos == "middle" else 960 if _cpos == "upper_middle" else 420
    prepared_emojis: list[dict[str, Any]] = []
    if allow_broll:
        for ec in extract_caption_emoji_cues(
            transcript_path, start_sec, end_sec, max_emojis=4, min_gap_sec=7.5, content_style=content_style
        ):
            sprite = _prerender_emoji_sprite(ec["emoji"])
            if sprite is not None:
                prepared_emojis.append({**ec, "bgr": sprite[0], "alpha": sprite[1]})

    # Keep SFX minimal, clean, subtle, and NEVER repeat the same sound effect twice in a clip
    max_sfx = int(style_profile.get("max_sfx", 2))
    sfx_db_cap = float(style_profile.get("sfx_db", -12.5))
    available_sfx = [p.stem.lower() for p in sorted(settings.sfx_dir.glob("*.wav"))] if settings.sfx_dir.exists() else []
    if allow_zoom_sfx and max_sfx > 0:
        cleaned_sfx: list[dict[str, Any]] = []
        used_names: set[str] = set()
        for s in sorted(sfx_cues, key=lambda x: float(x.get("at_sec", 0.0))):
            st = float(s.get("at_sec", 0.0))
            if not cleaned_sfx or (st - float(cleaned_sfx[-1]["at_sec"])) >= 10.0:
                chosen = str(s.get("sfx", "pop")).lower()
                if chosen in used_names:
                    # Pick a different unused subtle SFX so we never repeat the same sound
                    alternatives = [n for n in available_sfx if n not in used_names]
                    if alternatives:
                        chosen = alternatives[(clip_id + len(cleaned_sfx)) % len(alternatives)]
                used_names.add(chosen)
                cleaned_sfx.append({
                    "at_sec": st,
                    "sfx": chosen,
                    "volume_db": min(sfx_db_cap, float(s.get("volume_db", sfx_db_cap))),
                })
            if len(cleaned_sfx) >= max_sfx:
                break
        sfx_cues = cleaned_sfx
    else:
        sfx_cues = []

    # 1. Compute tripod-locked active speaker & split-screen crop track
    if on_progress:
        on_progress(5.0, "Tracking faces & locking camera (YuNet)...")
    tracker = ActiveSpeakerTracker(allow_camera_switching=allow_cam_switch)
    track, fps, _w, _h = tracker.compute_crop_track(src_path, start_sec, end_sec)
    if on_progress:
        on_progress(18.0, f"Encoding 9:16 video ({len(track)} frames)...")

    encoder = detect_video_encoder()
    out_w = settings.output_width
    out_h = settings.output_height

    # 2. Build FFmpeg command (input 0 = cropped rawvideo pipe, input 1 = source audio slice)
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
        f"{start_sec:.3f}",
        "-t",
        f"{duration:.3f}",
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

    # 3. Filter complex: subtle cinema polish + burn .ass subtitles + pro broadcast voice chain + sidechain-duck music + mix SFX
    filter_parts: list[str] = []
    ass_escaped = _escape_ffmpeg_filter_path(ass_path)
    fonts_escaped = _escape_ffmpeg_filter_path(settings.fonts_dir)
    # Subtle contrast/vibrancy + micro-sharpen restores crispness lost on 9:16 crops before burning sharp subtitles
    filter_parts.append(
        f"[0:v]eq=contrast=1.04:saturation=1.07:brightness=0.01,"
        f"unsharp=3:3:0.35:3:3:0.0,"
        f"ass='{ass_escaped}':fontsdir='{fonts_escaped}'[vout]"
    )

    # Pro podcast/Shorts broadcast voice chain: cut rumble -> vocal presence EQ -> dynamic leveling -> -14 LUFS -> smooth micro-fades
    fade_out_start = max(0.2, duration - 0.25)
    filter_parts.append(
        "[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
        "highpass=f=75,"
        "equalizer=f=3200:t=q:w=1.2:g=2.5,"
        "acompressor=threshold=-20dB:ratio=2.8:attack=15:release=140:makeup=2,"
        "loudnorm=I=-14:TP=-1.0:LRA=9,"
        f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_start:.3f}:d=0.25[voice_raw]"
    )

    mix_inputs: list[str] = []
    if music_idx is not None:
        filter_parts.append("[voice_raw]asplit=2[voice_main][voice_sc]")
        filter_parts.append(
            f"[{music_idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={settings.music_volume_db}dB[music_lvl]"
        )
        filter_parts.append(
            "[music_lvl][voice_sc]sidechaincompress=threshold=0.03:ratio=6:attack=25:release=280[music_ducked]"
        )
        mix_inputs.extend(["[voice_main]", "[music_ducked]"])
    else:
        mix_inputs.append("[voice_raw]")

    for idx_in, (stream_i, at_sec, vol_db) in enumerate(valid_sfx):
        delay_ms = max(0, int(round(at_sec * 1000)))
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

    cmd.extend(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out_path)])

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
    start_frame = int(round(start_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    total_frames = max(1, len(track))
    scrim_start_y, scrim_inv_mult = _build_bottom_caption_scrim(out_w, out_h)
    aborted = False
    try:
        assert proc.stdin is not None
        for idx, fc in enumerate(track):
            if should_abort and (idx % 10 == 0) and should_abort():
                aborted = True
                break
            ok, frame = cap.read()
            if not ok:
                break
            t_rel = idx / fps
            zoom = evaluate_zoom_factor(t_rel, zoom_cues)
            if fc.mode == "split":
                out_frame = _crop_frame_split_9_16(
                    frame, fc.center_x, fc.center_y, fc.secondary_x, fc.secondary_y, zoom, out_w, out_h
                )
            else:
                out_frame = _crop_frame_9_16(frame, fc.center_x, fc.center_y, zoom, out_w, out_h)

            # Composite contextual B-roll photo if active at this timestamp (face-safe + smooth in/out animation)
            broll_active = False
            for br in prepared_brolls:
                if br["at_sec"] <= t_rel <= br["end_sec"]:
                    br_prog = (t_rel - br["at_sec"]) / max(0.1, br["end_sec"] - br["at_sec"])
                    out_frame = _apply_broll_overlay(
                        out_frame, br["image_bgr"], br_prog, br["style"], face_center_y=fc.center_y
                    )
                    broll_active = True
                    break

            # Composite tasteful brand/topic pop-up badge (only when no B-roll is overlapping)
            if not broll_active:
                for pp in prepared_popups:
                    if pp["at_sec"] <= t_rel <= pp["end_sec"]:
                        pp_prog = (t_rel - pp["at_sec"]) / max(0.1, pp["end_sec"] - pp["at_sec"])
                        out_frame = _apply_popup_badge(out_frame, pp["label"], pp["icon_img"], pp_prog)
                        break

            # Composite top hook context box (learned sample white-box OR sleek 3.2s dark-glass retention hook)
            if top_hook_overlay is not None and not broll_active:
                out_frame = _apply_top_hook_box(
                    out_frame,
                    top_hook_overlay[0],
                    top_hook_overlay[1],
                    t_rel,
                    hook_duration=top_hook_duration,
                    y_ratio=top_hook_y_ratio,
                )

            # Subtle bottom gradient scrim behind caption zone so subtitles stay razor-sharp on bright footage
            out_frame[scrim_start_y:, :] = (
                out_frame[scrim_start_y:, :].astype(np.float32) * scrim_inv_mult
            ).astype(np.uint8)

            # Tasteful occasional full-color caption emoji pop-in above active subtitle line
            if not broll_active and prepared_emojis:
                for em in prepared_emojis:
                    if em["at_sec"] <= t_rel <= em["end_sec"]:
                        em_prog = (t_rel - em["at_sec"]) / max(0.1, em["end_sec"] - em["at_sec"])
                        out_frame = _apply_caption_emoji(
                            out_frame, em["bgr"], em["alpha"], em_prog, caption_margin_v=caption_margin_v
                        )
                        break

            # Ultra-thin 4px top retention progress bar (0% -> 100%)
            _apply_retention_progress_bar(out_frame, (idx + 1) / total_frames)

            proc.stdin.write(out_frame.tobytes())
            if on_progress and (idx % 15 == 0 or idx == total_frames - 1):
                pct = 18.0 + ((idx + 1) / total_frames) * 77.0
                on_progress(min(95.0, pct), f"Frame {idx + 1} / {total_frames} ({encoder})")
        try:
            proc.stdin.close()
        except Exception:
            pass
    except BrokenPipeError:
        pass
    finally:
        cap.release()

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
        out_path.unlink(missing_ok=True)
        raise RenderAbortedError("Render paused or deleted by user")

    if on_progress:
        on_progress(96.0, "Finalizing audio & MP4...")
    ret = proc.wait()
    err_thread.join(timeout=5.0)
    stderr_bytes = b"".join(stderr_chunks)
    if ret != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"FFmpeg render failed (code {ret}, encoder={encoder}): {err_msg}")

    if on_progress:
        on_progress(100.0, "Render complete")
    return out_path, ass_path
