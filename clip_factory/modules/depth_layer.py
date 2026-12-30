from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import settings


SELFIE_MODEL_PATH = settings.assets_dir / "models" / "selfie_segmenter.tflite"
RVM_ONNX_MODEL_PATH = settings.assets_dir / "models" / "rvm_mobilenetv3.onnx"

# Maximum beats allowed per Editing Mode
MODE_MAX_DEPTH_BEATS: dict[str, int] = {
    "viral": 2,
    "story": 1,
    "clean_pro": 1,
    "raw": 0,
}


def _hex_to_rgb(hex_str: str | None, default: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    raw = str(hex_str or "").strip().lstrip("#")
    if len(raw) == 6:
        try:
            return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
        except Exception:
            pass
    return default


def _load_condensed_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load bold condensed headline font (Anton -> Bebas Neue -> Impact -> Montserrat ExtraBold -> Arial Bold)."""
    candidates = [
        settings.fonts_dir / "Anton-Regular.ttf",
        settings.fonts_dir / "BebasNeue-Regular.ttf",
        settings.fonts_dir / "Impact.ttf",
        Path(r"C:\Windows\Fonts\impact.ttf"),
        settings.fonts_dir / "Montserrat-ExtraBold.ttf",
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for fp in candidates:
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), font_size)
            except Exception:
                continue
    return ImageFont.load_default()


def _clean_depth_text(raw: str, max_words: int = 4) -> str:
    """Normalize depth headline to ultra-punchy uppercase 1-4 words."""
    txt = re.sub(r"[\r\n\t]+", " ", str(raw or "")).strip()
    txt = re.sub(r"^[\"'`]+|[\"'`]+$", "", txt).strip()
    if not txt:
        return ""
    words = [w for w in txt.split() if w]
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words).upper()


def _wrap_depth_lines(text: str) -> list[str]:
    """Split 1-4 short words cleanly into 1 or 2 balanced stacked lines."""
    words = [w for w in text.split() if w]
    if not words:
        return []
    if len(words) == 1:
        return [words[0]]
    joined = " ".join(words)
    if len(joined) <= 9 and len(words) == 2:
        return [joined]
    # Balance into 2 stacked lines
    best_split = 1
    best_diff = 999
    for idx in range(1, len(words)):
        l1 = " ".join(words[:idx])
        l2 = " ".join(words[idx:])
        diff = abs(len(l1) - len(l2))
        if diff < best_diff:
            best_diff = diff
            best_split = idx
    return [" ".join(words[:best_split]), " ".join(words[best_split:])]


def _prerender_depth_text_layer(
    text: str,
    *,
    width: int = 1080,
    height: int = 1920,
    color_rgb: tuple[int, int, int] = (255, 255, 255),
    opacity: float = 0.92,
    head_top_ratio: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Pre-render massive uppercase bold condensed text centered across the upper-middle third
    (20%-46% default, or crown-anchored when `head_top_ratio` is detected so the speaker's
    head overlaps the lower ~25-30% of the headline while letters remain 100% readable).
    Returns (bgr_uint8, alpha_float32_H_W_1) at full output resolution.
    """
    clean = _clean_depth_text(text, max_words=4)
    lines = _wrap_depth_lines(clean)
    if not lines:
        return None

    if head_top_ratio is not None and 0.16 <= head_top_ratio <= 0.44:
        # Place bottom of massive text ~9% below speaker crown so head overlaps bottom edge cleanly
        band_bottom = int(height * min(0.47, max(0.32, head_top_ratio + 0.095)))
        band_top = int(height * max(0.11, (band_bottom / float(height)) - 0.25))
    else:
        band_top = int(height * 0.18)
        band_bottom = int(height * 0.45)
    band_h = max(120, band_bottom - band_top)
    max_w = int(width * 0.90)

    # Binary-search / step largest crisp font size that fits cleanly inside the upper-middle band
    chosen_font = None
    chosen_size = 110
    line_gap_ratio = 0.08
    for sz in range(250, 74, -6):
        fnt = _load_condensed_font(sz)
        dummy = ImageDraw.Draw(Image.new("RGBA", (16, 16)))
        bboxes = [dummy.textbbox((0, 0), ln, font=fnt) for ln in lines]
        max_lw = max((b[2] - b[0]) for b in bboxes)
        line_hs = [max(1, b[3] - b[1]) for b in bboxes]
        total_h = sum(line_hs) + int(sz * line_gap_ratio) * max(0, len(lines) - 1)
        if max_lw <= max_w and total_h <= band_h:
            chosen_font = fnt
            chosen_size = sz
            break
    if chosen_font is None:
        chosen_font = _load_condensed_font(84)
        chosen_size = 84

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    tdraw = ImageDraw.Draw(canvas)

    bboxes = [tdraw.textbbox((0, 0), ln, font=chosen_font) for ln in lines]
    line_hs = [max(1, b[3] - b[1]) for b in bboxes]
    gap = int(chosen_size * line_gap_ratio)
    total_h = sum(line_hs) + gap * max(0, len(lines) - 1)
    y_cursor = band_top + max(0, (band_h - total_h) // 2)

    fill_a = int(round(max(0.1, min(1.0, opacity)) * 255))
    shadow_a = int(round(fill_a * 0.58))
    stroke_w = max(2, chosen_size // 42)

    for ln, bb, lh in zip(lines, bboxes, line_hs):
        lw = bb[2] - bb[0]
        x = (width - lw) // 2 - bb[0]
        y = y_cursor - bb[1]
        # Soft drop shadow behind letters for cinema depth separation
        sdraw.text((x, y + max(8, chosen_size // 16)), ln, font=chosen_font, fill=(0, 0, 0, shadow_a))
        # Crisp main text with subtle dark edge stroke for bright-wall legibility
        tdraw.text(
            (x, y),
            ln,
            font=chosen_font,
            fill=(color_rgb[0], color_rgb[1], color_rgb[2], fill_a),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, int(fill_a * 0.35)),
        )
        y_cursor += lh + gap

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=14))
    merged = Image.alpha_composite(shadow_layer, canvas)
    rgba = np.asarray(merged, dtype=np.uint8)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = (rgba[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    return bgr, alpha


# ---------------------------------------------------------------------------
# Fast Foreground Segmentation (MediaPipe Selfie Segmentation + optional RVM ONNX)
# ---------------------------------------------------------------------------
class DepthSegmenter:
    """
    Zero-CUDA-conflict foreground person segmenter with temporal EMA smoothing,
    morphological cleanup, and Gaussian edge feathering.
    Supports `DEPTH_MODEL="mediapipe"` (default) and optional `"rvm_onnx"`.
    """

    def __init__(
        self,
        *,
        model_backend: str | None = None,
        ema_alpha: float = 0.65,
        feather_px: int = 5,
        work_width: int = 384,
    ) -> None:
        self.backend_req = str(model_backend or settings.depth_model or "mediapipe").strip().lower()
        self.backend_active = "none"
        self.ema_alpha = float(np.clip(ema_alpha, 0.25, 0.92))
        self.feather_ksize = max(3, int(feather_px) | 1)
        self.work_width = max(256, int(work_width))
        self._mp_segmenter: Any = None
        self._mp_module: Any = None
        self._rvm_session: Any = None
        self._rvm_rec: list[Any] | None = None
        self._prev_alpha: np.ndarray | None = None
        self._ts_ms: int = 0
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._init_backend()

    def _init_backend(self) -> None:
        # Optional Robust Video Matting ONNX backend if configured & installed
        if self.backend_req == "rvm_onnx" and RVM_ONNX_MODEL_PATH.exists():
            try:
                import onnxruntime as ort  # type: ignore

                self._rvm_session = ort.InferenceSession(
                    str(RVM_ONNX_MODEL_PATH),
                    providers=["CPUExecutionProvider"],
                )
                self._rvm_rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]
                self.backend_active = "rvm_onnx"
                return
            except Exception:
                self._rvm_session = None

        # Default fast, zero-CUDA-conflict MediaPipe Selfie Segmenter
        if SELFIE_MODEL_PATH.exists():
            try:
                import mediapipe as mp
                from mediapipe.tasks.python import BaseOptions, vision

                opts = vision.ImageSegmenterOptions(
                    base_options=BaseOptions(model_asset_path=str(SELFIE_MODEL_PATH)),
                    running_mode=vision.RunningMode.VIDEO,
                    output_confidence_masks=True,
                    output_category_mask=False,
                )
                self._mp_segmenter = vision.ImageSegmenter.create_from_options(opts)
                self._mp_module = mp
                self.backend_active = "mediapipe"
                return
            except Exception:
                self._mp_segmenter = None

    @property
    def available(self) -> bool:
        return self.backend_active in ("mediapipe", "rvm_onnx")

    def reset_temporal(self) -> None:
        """Reset EMA & recurrent state cleanly at the start of a new beat or camera cut."""
        self._prev_alpha = None
        if self.backend_active == "rvm_onnx":
            self._rvm_rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]

    def close(self) -> None:
        if self._mp_segmenter is not None:
            try:
                self._mp_segmenter.close()
            except Exception:
                pass
            self._mp_segmenter = None
        self._rvm_session = None

    def _infer_raw_mask(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Run fast segmentation at compact working resolution -> float32 mask in [0, 1]."""
        h, w = frame_bgr.shape[:2]
        if w > self.work_width:
            scale = self.work_width / float(w)
            sw = self.work_width
            sh = max(64, int(round(h * scale)))
            small_bgr = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small_bgr = frame_bgr
            sh, sw = h, w

        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        if self.backend_active == "rvm_onnx" and self._rvm_session is not None and self._rvm_rec is not None:
            try:
                src = (small_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                ds_ratio = np.array([0.5], dtype=np.float32)
                outputs = self._rvm_session.run(
                    None,
                    {
                        "src": src,
                        "r1i": self._rvm_rec[0],
                        "r2i": self._rvm_rec[1],
                        "r3i": self._rvm_rec[2],
                        "r4i": self._rvm_rec[3],
                        "downsample_ratio": ds_ratio,
                    },
                )
                pha = np.squeeze(outputs[1]).astype(np.float32)
                self._rvm_rec = [outputs[2], outputs[3], outputs[4], outputs[5]]
                return np.clip(pha, 0.0, 1.0)
            except Exception:
                return None

        if self.backend_active == "mediapipe" and self._mp_segmenter is not None and self._mp_module is not None:
            try:
                self._ts_ms += 33
                mp_img = self._mp_module.Image(
                    image_format=self._mp_module.ImageFormat.SRGB,
                    data=np.ascontiguousarray(small_rgb),
                )
                res = self._mp_segmenter.segment_for_video(mp_img, self._ts_ms)
                if res.confidence_masks:
                    arr = np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
                    if arr.ndim == 2:
                        return np.clip(arr, 0.0, 1.0)
            except Exception:
                return None
        return None

    def segment_mask(self, frame_bgr: np.ndarray, *, smooth_temporal: bool = True) -> np.ndarray | None:
        """
        Return full-resolution float32 foreground alpha mask `(H, W)` with:
          - Temporal EMA smoothing (`alpha ~ 0.65`)
          - Light morphological cleanup (closes hair/shirt pinholes, removes speckle)
          - Smooth 3-5px Gaussian edge feathering
        """
        raw = self._infer_raw_mask(frame_bgr)
        if raw is None:
            return None

        # Light morphological cleanup at working resolution (fast + eliminates noise specks)
        cleaned = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, self._morph_kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, self._morph_kernel)

        # Temporal EMA smoothing across consecutive frames within a beat
        if smooth_temporal and self._prev_alpha is not None and self._prev_alpha.shape == cleaned.shape:
            a = self.ema_alpha
            smoothed = (a * cleaned) + ((1.0 - a) * self._prev_alpha)
        else:
            smoothed = cleaned
        if smooth_temporal:
            self._prev_alpha = smoothed

        # Soft contrast curve on mask transition so foreground core is crisp while hair stays feathered
        soft = np.clip((smoothed - 0.18) / 0.66, 0.0, 1.0)

        h, w = frame_bgr.shape[:2]
        if soft.shape[0] != h or soft.shape[1] != w:
            full_mask = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            full_mask = soft

        # 3-5px Gaussian edge feathering for silky hair & shoulder borders
        feathered = cv2.GaussianBlur(full_mask, (self.feather_ksize, self.feather_ksize), 1.35)
        return np.clip(feathered, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Automatic Geometry & Readability Guard + 3-Layer Cinema Compositor
# ---------------------------------------------------------------------------
def evaluate_depth_geometry(
    sample_frames_bgr: list[np.ndarray],
    segmenter: DepthSegmenter,
) -> tuple[bool, str, dict[str, float]]:
    """
    Sample 3 frames in a candidate depth beat window and verify:
      - Speaker mask area is between 18% and 70% of the 9:16 frame
      - Enough open background headroom / side space in the upper-middle text band (20%-46%)
        so the headline remains clearly readable behind the speaker.
    """
    if not sample_frames_bgr or not segmenter.available:
        return False, "segmenter_unavailable", {}

    fg_ratios: list[float] = []
    band_open_ratios: list[float] = []
    headroom_open_ratios: list[float] = []
    head_top_ratios: list[float] = []

    segmenter.reset_temporal()
    for frm in sample_frames_bgr:
        mask = segmenter._infer_raw_mask(frm)
        if mask is None or mask.size == 0:
            continue
        fg_bin = mask >= 0.45
        fg_ratios.append(float(np.mean(fg_bin)))

        mh = mask.shape[0]
        # Detect top crown of speaker's head (first row where foreground spans >=12% of width)
        row_cov = np.mean(fg_bin, axis=1)
        crown_rows = np.where(row_cov >= 0.12)[0]
        crown_r = float(crown_rows[0]) / float(mh) if crown_rows.size > 0 else 0.25
        head_top_ratios.append(crown_r)

        band = fg_bin[int(mh * 0.16):int(mh * 0.44), :]
        headroom = fg_bin[int(mh * 0.10):int(mh * 0.28), :]
        band_open_ratios.append(float(1.0 - np.mean(band)) if band.size else 0.0)
        headroom_open_ratios.append(float(1.0 - np.mean(headroom)) if headroom.size else 0.0)

    segmenter.reset_temporal()
    if not fg_ratios:
        return False, "no_valid_masks", {}

    med_fg = float(np.median(fg_ratios))
    med_band_open = float(np.median(band_open_ratios))
    med_head_open = float(np.median(headroom_open_ratios))
    med_crown = float(np.median(head_top_ratios))
    metrics = {
        "fg_ratio": round(med_fg, 3),
        "band_open_ratio": round(med_band_open, 3),
        "headroom_open_ratio": round(med_head_open, 3),
        "head_top_ratio": round(med_crown, 3),
    }

    if med_fg < 0.18:
        return False, f"speaker_too_small ({med_fg:.0%})", metrics
    if med_fg > 0.68:
        return False, f"speaker_too_large ({med_fg:.0%})", metrics
    if med_crown < 0.16 and med_band_open < 0.45:
        return False, f"head_too_high_for_depth (crown={med_crown:.0%})", metrics
    if med_band_open < 0.36 and med_head_open < 0.42:
        return False, f"insufficient_headroom (band_open={med_band_open:.0%}, head_open={med_head_open:.0%})", metrics

    return True, "ok", metrics


def _ease_out_cubic(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return 1.0 - ((1.0 - t) ** 3)


def _ease_in_cubic(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return t * t * t


def composite_depth_frame(
    frame_bgr: np.ndarray,
    fg_alpha: np.ndarray,
    text_bgr: np.ndarray,
    text_alpha: np.ndarray,
    *,
    elapsed_sec: float,
    beat_duration_sec: float,
) -> np.ndarray:
    """
    Composite 3 cinema layers cleanly:
      1) Original frame with subtle background depth boost (~12% darken + light blur ONLY on `1 - alpha`)
      2) Massive depth text behind speaker with smooth 200ms slide-up + fade-in / fade-out easing
      3) Sharp original foreground speaker composited over the text using feathered float alpha mask
    """
    h, w = frame_bgr.shape[:2]
    fade_in_sec = 0.20
    fade_out_sec = 0.22
    remaining = max(0.0, beat_duration_sec - elapsed_sec)

    if elapsed_sec < fade_in_sec:
        in_p = _ease_out_cubic(elapsed_sec / fade_in_sec)
        envelope = in_p
        slide_y = int(round((1.0 - in_p) * 38.0))
    elif remaining < fade_out_sec:
        out_p = _ease_in_cubic(remaining / fade_out_sec)
        envelope = out_p
        slide_y = -int(round((1.0 - out_p) * 14.0))
    else:
        envelope = 1.0
        slide_y = 0

    if envelope <= 0.01:
        return frame_bgr

    # Layer 1: Fast half-res background depth boost (12% darken + light bokeh ONLY on background `1 - fg_alpha`)
    bg_small = cv2.resize(frame_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(bg_small, (7, 7), 1.6)
    bg_blur = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg_dark_factor = np.float32(1.0 - (0.12 * envelope))
    bg_boosted = bg_blur.astype(np.float32) * bg_dark_factor

    # Layer 2: Shift massive depth text smoothly by `slide_y` and blend onto background
    if slide_y != 0:
        t_bgr = np.zeros_like(text_bgr)
        t_alp = np.zeros_like(text_alpha)
        if slide_y > 0:
            t_bgr[slide_y:, :] = text_bgr[: h - slide_y, :]
            t_alp[slide_y:, :] = text_alpha[: h - slide_y, :]
        else:
            sy = -slide_y
            t_bgr[: h - sy, :] = text_bgr[sy:, :]
            t_alp[: h - sy, :] = text_alpha[sy:, :]
    else:
        t_bgr = text_bgr
        t_alp = text_alpha

    eff_t_alpha = t_alp * envelope
    behind_speaker = bg_boosted * (1.0 - eff_t_alpha) + t_bgr.astype(np.float32) * eff_t_alpha

    # Layer 3: Composite sharp untouched original foreground speaker over text using feathered float alpha
    fg_a = fg_alpha[:, :, None]
    out = behind_speaker * (1.0 - fg_a) + frame_bgr.astype(np.float32) * fg_a
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Mode-Aware Depth Beat Planning & Preparation Helper
# ---------------------------------------------------------------------------
def resolve_depth_beats_for_clip(
    plan: dict[str, Any],
    *,
    duration_sec: float,
    mode_key: str | None,
    accent_color_hex: str | None = None,
) -> list[dict[str, Any]]:
    """
    Resolve active `depth_beats` for a clip respecting:
      - Global `settings.enable_depth_layer`
      - Per-clip / Quick Clip toggle `plan["enable_depth_layer"]`
      - Editing Mode defaults (`viral`: up to 2, `story`: 1, `clean_pro`: 1 opening hook, `raw`: 0)
      - Optional manual override text from Review Queue `plan["depth_text_override"]`
    """
    explicit_toggle = plan.get("enable_depth_layer")
    if explicit_toggle is False:
        return []
    if explicit_toggle is None and not settings.enable_depth_layer:
        return []
    if bool(plan.get("no_clickbait", False)):
        return []

    mk = str(mode_key or plan.get("resolved_mode") or "viral").strip().lower()
    max_beats = MODE_MAX_DEPTH_BEATS.get(mk, 2)
    # If user explicitly toggled ON inside Review Queue even on `raw`, allow 1 opening beat
    if max_beats == 0:
        if explicit_toggle is True and str(plan.get("depth_text_override") or "").strip():
            max_beats = 1
        else:
            return []

    accent_rgb = _hex_to_rgb(accent_color_hex, default=(255, 230, 0))
    raw_beats = plan.get("depth_beats") if isinstance(plan.get("depth_beats"), list) else []
    override_txt = _clean_depth_text(str(plan.get("depth_text_override") or ""), max_words=4)

    candidates: list[dict[str, Any]] = []
    if override_txt:
        # User manually tweaked the opening depth text in Review Queue
        candidates.append({
            "at_sec": 0.20,
            "duration_sec": min(3.0, max(2.2, duration_sec * 0.22)),
            "text": override_txt,
            "color_rgb": (255, 255, 255),
            "is_opening": True,
        })

    for idx, b in enumerate(raw_beats):
        if not isinstance(b, dict):
            continue
        txt = _clean_depth_text(str(b.get("text") or ""), max_words=4)
        if not txt:
            continue
        at_s = max(0.15, float(b.get("at_sec", 0.2)))
        dur_s = float(np.clip(float(b.get("duration_sec", 2.6)), 2.0, 3.4))
        if at_s + 1.2 >= duration_sec:
            continue
        is_open = at_s <= 1.2
        if override_txt and is_open:
            continue
        # Clean Pro mode: opening hook beat only
        if mk == "clean_pro" and not is_open:
            continue
        c_style = str(b.get("color_style") or ("white" if is_open else "accent")).strip().lower()
        c_rgb = accent_rgb if c_style == "accent" else (255, 255, 255)
        candidates.append({
            "at_sec": round(at_s, 2),
            "duration_sec": round(min(dur_s, max(1.8, duration_sec - at_s - 0.3)), 2),
            "text": txt,
            "color_rgb": c_rgb,
            "is_opening": is_open,
        })

    # Smart auto-synthesis if Gemini didn't emit depth_beats yet (e.g. older clip re-render)
    if not candidates:
        hook_src = str(plan.get("hook_banner_text") or plan.get("hook_text") or "").strip()
        short_hook = _clean_depth_text(hook_src, max_words=3)
        if short_hook and duration_sec >= 8.0:
            candidates.append({
                "at_sec": 0.20,
                "duration_sec": min(2.8, max(2.2, duration_sec * 0.20)),
                "text": short_hook,
                "color_rgb": (255, 255, 255),
                "is_opening": True,
            })
        if max_beats >= 2:
            stats = plan.get("stat_callouts") if isinstance(plan.get("stat_callouts"), list) else []
            for st in stats:
                if isinstance(st, dict):
                    st_txt = _clean_depth_text(str(st.get("text") or ""), max_words=2)
                    st_at = float(st.get("at_sec", 0.0))
                    if st_txt and st_at >= 5.5 and st_at + 2.5 < duration_sec:
                        candidates.append({
                            "at_sec": round(st_at, 2),
                            "duration_sec": 2.4,
                            "text": st_txt,
                            "color_rgb": accent_rgb,
                            "is_opening": False,
                        })
                        break

    # Deduplicate overlapping beats and enforce max_beats
    candidates.sort(key=lambda x: float(x["at_sec"]))
    selected: list[dict[str, Any]] = []
    for c in candidates:
        if selected:
            prev_end = float(selected[-1]["at_sec"]) + float(selected[-1]["duration_sec"])
            if float(c["at_sec"]) < prev_end + 1.5:
                continue
        c["end_sec"] = round(float(c["at_sec"]) + float(c["duration_sec"]), 2)
        selected.append(c)
        if len(selected) >= max_beats:
            break

    return selected


def prepare_validated_depth_beats(
    *,
    src_path: Path,
    start_frame: int,
    kept_indices: list[int],
    track: list[Any],
    fps: float,
    out_w: int,
    out_h: int,
    framing_mode: str,
    candidate_beats: list[dict[str, Any]],
    crop_fn: Any,
    zoom_cues: list[dict[str, Any]],
    eval_zoom_fn: Any,
    broll_windows: list[tuple[float, float]] | None = None,
) -> tuple[list[dict[str, Any]], DepthSegmenter | None]:
    """
    Validate each candidate depth beat via the 3-frame Automatic Geometry & Readability Guard,
    pre-render the massive cinema text canvas for passed beats, and return `(validated_beats, segmenter)`.
    Never segments outside validated beat windows!
    """
    if not candidate_beats or framing_mode != "vertical_9_16":
        return [], None

    segmenter = DepthSegmenter()
    if not segmenter.available:
        return [], None

    total_frames = len(kept_indices)
    if total_frames < 15:
        segmenter.close()
        return [], None

    cap = cv2.VideoCapture(str(src_path))
    validated: list[dict[str, Any]] = []
    try:
        for beat in candidate_beats:
            at_s = float(beat["at_sec"])
            end_s = float(beat["end_sec"])

            # Skip if overlapping a fullscreen B-roll cutaway
            if broll_windows and any(not (end_s <= bs or at_s >= be) for bs, be in broll_windows):
                continue

            f_start = max(0, int(round(at_s * fps)))
            f_end = min(total_frames - 1, int(round(end_s * fps)))
            if f_end - f_start < max(12, int(round(fps * 1.0))):
                continue

            # Single-speaker framing ONLY (skip if any frame in window is split-screen or wide_blur/wide_black)
            modes_in_win = {
                getattr(track[min(kept_indices[fi], len(track) - 1)], "mode", "single")
                for fi in range(f_start, f_end + 1, max(1, (f_end - f_start) // 12))
            }
            if any(m != "single" for m in modes_in_win):
                continue

            # Sample 3 frames (20%, 50%, 80% of beat window) for geometry & readability guard
            sample_idxs = [
                f_start + int((f_end - f_start) * frac)
                for frac in (0.20, 0.50, 0.80)
            ]
            sample_frames: list[np.ndarray] = []
            for fi in sample_idxs:
                src_rel_idx = kept_indices[fi]
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + src_rel_idx)
                ok, raw_frm = cap.read()
                if not ok or raw_frm is None:
                    continue
                fc = track[min(src_rel_idx, len(track) - 1)]
                z = eval_zoom_fn(fi / fps, zoom_cues)
                cropped = crop_fn(raw_frm, fc.center_x, fc.center_y, z, out_w, out_h)
                sample_frames.append(cropped)

            passed, _reason, metrics = evaluate_depth_geometry(sample_frames, segmenter)
            if not passed:
                continue

            rendered_txt = _prerender_depth_text_layer(
                beat["text"],
                width=out_w,
                height=out_h,
                color_rgb=beat.get("color_rgb") or (255, 255, 255),
                opacity=0.92,
                head_top_ratio=metrics.get("head_top_ratio"),
            )
            if rendered_txt is None:
                continue

            validated.append({
                "at_sec": at_s,
                "end_sec": end_s,
                "duration_sec": round(end_s - at_s, 2),
                "f_start": f_start,
                "f_end": f_end,
                "text": beat["text"],
                "is_opening": bool(beat.get("is_opening", False)),
                "text_bgr": rendered_txt[0],
                "text_alpha": rendered_txt[1],
                "metrics": metrics,
            })
    finally:
        cap.release()

    if not validated:
        segmenter.close()
        return [], None

    segmenter.reset_temporal()
    return validated, segmenter
