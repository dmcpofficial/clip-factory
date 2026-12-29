from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

import cv2
from google.genai import types
from pydantic import BaseModel, Field

from config import settings
from modules.downloader import download_source_media
from modules.gemini_client import generate_content_with_fallback


class SampleStyleBlueprint(BaseModel):
    layout_style: Literal["single_speaker", "split_screen", "broll_heavy", "text_overlay_top"] = Field(
        default="single_speaker",
        description="Dominant framing layout observed in the sample video screenshots.",
    )
    caption_style: Literal["bold_center", "bold_bottom", "minimal_white", "boxed_highlight", "none"] = Field(
        default="bold_bottom",
        description="Caption/subtitle visual style seen in the sample screenshots.",
    )
    caption_color_hex: str = Field(
        default="#FFFF00",
        description="Active highlight caption hex color observed in the sample (e.g. #FFFF00 yellow, #00FF88 green, #FFFFFF white).",
    )
    caption_position: Literal["bottom", "middle", "upper_middle"] = Field(
        default="bottom",
        description="Vertical placement of captions in the sample screenshots.",
    )
    uses_top_hook_box: bool = Field(
        default=False,
        description="True if the sample displays a bold hook title/headline box at the top of the video (e.g. white box with black text).",
    )
    top_hook_box_style: Literal["white_box_black_text", "dark_box_white_text", "none"] = Field(
        default="none",
        description="Visual style of the top hook box if uses_top_hook_box is True.",
    )
    speaker_credit_text: str = Field(
        default="",
        description="Small persistent speaker name/role credit line shown under captions if present in the sample (e.g. 'Howard Lutnick | US Commerce Secretary'). Leave empty if none.",
    )
    uses_broll_overlays: bool = Field(
        default=True,
        description="Whether the sample uses B-roll photos/video cutaways.",
    )
    uses_logo_popups: bool = Field(
        default=True,
        description="Whether the sample uses small brand/topic pop-up icons or badges.",
    )
    zoom_intensity: Literal["none", "subtle", "punchy"] = Field(
        default="subtle",
        description="Camera zoom energy inferred from framing tightness and cuts.",
    )
    pacing_notes: str = Field(
        default="",
        description="Concise 1-2 sentence editing instructions to replicate the sample's look & pacing.",
    )
    style_summary: str = Field(
        default="",
        description="Short 1-sentence human-readable summary of the detected sample style.",
    )


def extract_3_sample_screenshots(video_path: Path, out_dir: Path) -> list[Path]:
    """
    Capture 3 well-spaced randomized screenshots (Hook ~18%, Mid ~50%, Late ~80%)
    from a sample video so Gemini Vision can analyze its exact layout, captions, and overlays.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open sample video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total_frames <= 10:
        # Fallback if container lacks frame count header
        total_frames = int(fps * 20)

    # 3 distinct zones with slight random jitter so we cover Hook, Body, and Payoff
    zones = [
        (0.12, 0.28),
        (0.42, 0.58),
        (0.72, 0.88),
    ]
    saved: list[Path] = []
    for idx, (lo, hi) in enumerate(zones, start=1):
        frac = random.uniform(lo, hi)
        frame_no = max(1, min(total_frames - 2, int(total_frames * frac)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        # Resize to max 720px tall for fast Gemini Vision upload while keeping caption details sharp
        h, w = frame.shape[:2]
        if h > 720:
            scale = 720.0 / h
            frame = cv2.resize(frame, (int(w * scale), 720), interpolation=cv2.INTER_AREA)
        out_jpg = out_dir / f"sample_ss_{idx}.jpg"
        cv2.imwrite(str(out_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        saved.append(out_jpg)

    cap.release()
    return saved


_OCR_ENGINE = None


def _run_local_ocr(image_path: Path) -> str:
    """Run fast local OCR (RapidOCR ONNX) on a sample screenshot to extract on-screen captions/banners."""
    global _OCR_ENGINE
    try:
        if _OCR_ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR
            _OCR_ENGINE = RapidOCR()
        result, _ = _OCR_ENGINE(str(image_path))
        if not result:
            return ""
        lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
        return " | ".join(lines)
    except Exception:
        return ""


def analyze_sample_video(
    sample_url: str,
    campaign_id: int,
    campaign_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Download a campaign's sample/example clip, capture 3 randomized screenshots:
      - 2 screenshots (ss_1, ss_3) -> local RapidOCR text extraction (saves Gemini Vision tokens!)
      - 1 screenshot  (ss_2)       -> sent directly to Gemini Vision + OCR text + campaign rules
    Produces a SampleStyleBlueprint aligned with the campaign's guide/conditions.
    """
    settings.ensure_directories()
    samples_dir = settings.storage_dir / "samples" / f"camp_{campaign_id}"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Reuse our unified downloader (YouTube / Google Drive / Dropbox with ID cache!)
    dl_info = download_source_media(sample_url, source_video_id=90000 + int(campaign_id))
    video_path = Path(dl_info["local_path"])

    ss_paths = extract_3_sample_screenshots(video_path, samples_dir)
    if not ss_paths:
        raise RuntimeError("Could not extract screenshots from sample video.")

    # Split 3 screenshots: 1 visual frame to Gemini (middle frame) + 2 frames via local OCR
    visual_ss = ss_paths[1] if len(ss_paths) >= 2 else ss_paths[0]
    ocr_targets = [p for p in ss_paths if p != visual_ss][:2]
    ocr_results = []
    for idx, op in enumerate(ocr_targets, start=1):
        txt = _run_local_ocr(op)
        ocr_results.append(f"OCR Frame {idx} ({op.name}): {txt or '(no readable text detected)'}")
    ocr_block = "\n".join(ocr_results)

    rules = campaign_rules or {}
    guidelines_txt = json.dumps(
        {
            "campaign_summary": rules.get("campaign_summary", ""),
            "editing_guidelines": rules.get("editing_guidelines", []),
            "allow_zoom_sfx": rules.get("allow_zoom_sfx", True),
            "allow_broll_overlays": rules.get("allow_broll_overlays", True),
            "allow_camera_switching": rules.get("allow_camera_switching", True),
            "allow_background_music": rules.get("allow_background_music", True),
        },
        ensure_ascii=False,
    )

    prompt = (
        "You are a senior YouTube Shorts visual style director.\n"
        "From an OFFICIAL SAMPLE/EXAMPLE video provided by a Content Rewards campaign, we captured 3 random-time screenshots:\n"
        "- 1 screenshot is attached visually below.\n"
        "- The other 2 screenshots were read via local OCR (text provided below).\n\n"
        "TASK:\n"
        "1. Study the attached screenshot + the 2 OCR frame texts to identify:\n"
        "   - layout (single_speaker / split_screen / broll_heavy / text_overlay_top)\n"
        "   - caption style, caption placement (bottom / middle / upper_middle), and active highlight hex color\n"
        "   - whether there is a TOP HOOK TEXT BOX (e.g. white box with black bold headline at top -> set uses_top_hook_box=True, top_hook_box_style='white_box_black_text')\n"
        "   - whether there is a persistent SPEAKER CREDIT TAGLINE under the captions (e.g. 'Howard Lutnick | US Commerce Secretary' -> put the exact string in speaker_credit_text)\n"
        "   - B-roll usage, logo popups, and zoom energy.\n"
        "2. Return a structured JSON SampleStyleBlueprint so our automated editor makes the next Shorts look like this sample.\n"
        "3. STRICT COMPLIANCE: Campaign guide/conditions below ALWAYS take priority if there is any conflict.\n\n"
        f"LOCAL OCR FROM OTHER 2 SAMPLE SCREENSHOTS:\n{ocr_block}\n\n"
        f"CAMPAIGN GUIDE / CONDITIONS:\n{guidelines_txt}"
    )

    contents: list[Any] = [
        prompt,
        types.Part.from_bytes(data=visual_ss.read_bytes(), mime_type="image/jpeg"),
    ]

    response = generate_content_with_fallback(
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SampleStyleBlueprint,
            temperature=0.2,
        ),
    )

    blueprint = SampleStyleBlueprint.model_validate_json(response.text).model_dump()
    blueprint["sample_url"] = sample_url
    blueprint["screenshot_files"] = [p.name for p in ss_paths]
    blueprint["visual_frame"] = visual_ss.name
    blueprint["ocr_texts"] = ocr_results
    return blueprint
