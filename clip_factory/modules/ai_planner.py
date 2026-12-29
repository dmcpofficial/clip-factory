from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import settings
from modules.gemini_client import generate_content_with_fallback


class ZoomCue(BaseModel):
    at_sec: float = Field(description="Seconds from start of this clip (relative timestamp).")
    scale: float = Field(default=1.07, ge=1.02, le=1.09, description="Gentle face-safe zoom factor (1.04-1.09).")
    duration_sec: float = Field(default=2.0, ge=0.5, le=6.0, description="Duration of zoom effect.")
    style: Literal["punch_in", "zoom_out", "slow_push", "reset"] = Field(default="slow_push")


SfxName = Literal[
    "whoosh",
    "swoosh_soft",
    "pop",
    "blip",
    "ding",
    "click",
    "snap",
    "riser",
    "boom",
    "impact_sub",
    "chime_up",
    "glitch_tick",
]


class SfxCue(BaseModel):
    at_sec: float = Field(description="Seconds from start of this clip (relative timestamp).")
    sfx: SfxName = Field(default="pop")
    volume_db: float = Field(default=-13.0, ge=-18.0, le=-10.0)


class BrollCue(BaseModel):
    at_sec: float = Field(description="Relative timestamp (seconds from clip start) to show contextual B-roll photo.")
    duration_sec: float = Field(default=2.5, ge=1.5, le=3.5, description="Duration in seconds (2.0-3.2s recommended).")
    search_query: str = Field(description="Short 2-4 word visual search query matching what the speaker says (e.g. 'New York Wall Street', 'stock market chart', 'business conference').")
    style: Literal["fullscreen", "pip_top"] = Field(default="fullscreen", description="Prefer 'fullscreen' Ken Burns cutaway so it never blocks the speaker's face.")


class PopupCue(BaseModel):
    at_sec: float = Field(description="Exact relative timestamp (seconds from clip start) when the speaker says the brand/entity/topic.")
    duration_sec: float = Field(default=2.2, ge=1.4, le=3.2, description="Short tasteful popup duration (1.6-2.6s).")
    label: str = Field(description="Short 1-3 word display label (e.g. 'Amazon', 'JP Morgan', 'Wall Street').")
    logo_domain: str = Field(default="", description="Official website domain if a well-known brand/company is mentioned (e.g. 'amazon.com', 'jpmorgan.com', 'apple.com', 'tesla.com'). Leave empty if not a brand.")
    search_query: str = Field(default="", description="Fallback 2-3 word image query if logo_domain is empty.")


class PlannedClip(BaseModel):
    title: str = Field(description="High-CTR YouTube Shorts title under 75 chars.")
    hook_text: str = Field(description="Opening 2-second hook line to verify strong retention.")
    description: str = Field(description="YouTube Shorts description including required hashtags.")
    tags: list[str] = Field(default_factory=list, description="5-10 relevant Shorts tags.")
    start_sec: float = Field(description="Absolute start timestamp in source video (seconds).")
    end_sec: float = Field(description="Absolute end timestamp in source video (seconds).")
    viral_score: float = Field(ge=0.0, le=100.0, description="Predicted retention/virality score 0-100.")
    music_mood: Literal["tension", "hype", "podcast_ambient", "comedy_quirky", "none"] = Field(default="podcast_ambient")
    rationale: str = Field(default="", description="Why this moment will hold >80% retention.")
    zoom_cues: list[ZoomCue] = Field(default_factory=list)
    sfx_cues: list[SfxCue] = Field(default_factory=list)
    broll_cues: list[BrollCue] = Field(default_factory=list)
    popup_cues: list[PopupCue] = Field(default_factory=list)


def resolve_editing_permissions(rules: dict[str, Any] | None) -> dict[str, bool]:
    """
    Determine whether zoom/SFX, B-roll photo cutaways, and camera switching are allowed.
    Defaults to True unless campaign rules explicitly forbid them.
    """
    r = rules or {}
    text_blob = " ".join(
        [
            str(r.get("campaign_summary") or ""),
            " ".join(str(x) for x in (r.get("editing_guidelines") or [])),
            " ".join(str(x) for x in (r.get("banned_words") or [])),
        ]
    ).lower()

    allow_zoom_sfx = bool(r.get("allow_zoom_sfx", True))
    allow_broll = bool(r.get("allow_broll_overlays", True))
    allow_cam_switch = bool(r.get("allow_camera_switching", True))
    allow_music = bool(r.get("allow_background_music", True))

    if any(p in text_blob for p in ("no zoom", "don't zoom", "do not zoom", "no sfx", "no sound effect", "raw clip only", "unedited only")):
        allow_zoom_sfx = False
    if any(p in text_blob for p in ("no b-roll", "no broll", "no stock", "no photo overlay", "no image overlay", "no overlays", "original footage only", "raw clip only")):
        allow_broll = False
    if any(p in text_blob for p in ("no split screen", "no split-screen", "no camera switch", "do not switch camera", "raw clip only")):
        allow_cam_switch = False
    if any(p in text_blob for p in ("no music", "no background music", "don't add music", "do not add music", "without music", "original audio only", "raw audio only")):
        allow_music = False

    return {
        "allow_zoom_sfx": allow_zoom_sfx,
        "allow_broll_overlays": allow_broll,
        "allow_camera_switching": allow_cam_switch,
        "allow_background_music": allow_music,
    }


ContentStyle = Literal[
    "podcast",
    "funny_comedy",
    "livestream_gaming",
    "interview_news",
    "motivational_speech",
]

STYLE_PROFILES: dict[str, dict[str, Any]] = {
    "podcast": {
        "max_zoom": 1.08,
        "max_sfx": 2,
        "sfx_db": -13.0,
        "allow_fullscreen_broll": True,
        "allow_popups": True,
        "allow_split_screen": True,
        "default_music": "podcast_ambient",
    },
    "funny_comedy": {
        "max_zoom": 1.10,
        "max_sfx": 2,
        "sfx_db": -11.5,
        "allow_fullscreen_broll": False,  # Keep funny facial expressions/reactions visible!
        "allow_popups": True,
        "allow_split_screen": True,
        "default_music": "none",  # Don't drown out comedic timing & laughter
    },
    "livestream_gaming": {
        "max_zoom": 1.05,
        "max_sfx": 1,
        "sfx_db": -13.0,
        "allow_fullscreen_broll": False,  # Never cover gameplay or live stream action
        "allow_popups": True,
        "allow_split_screen": False,
        "default_music": "none",  # Streams already have live/game audio
    },
    "interview_news": {
        "max_zoom": 1.07,
        "max_sfx": 1,
        "sfx_db": -14.0,
        "allow_fullscreen_broll": True,
        "allow_popups": True,
        "allow_split_screen": True,
        "default_music": "podcast_ambient",
    },
    "motivational_speech": {
        "max_zoom": 1.09,
        "max_sfx": 2,
        "sfx_db": -12.5,
        "allow_fullscreen_broll": True,
        "allow_popups": True,
        "allow_split_screen": False,
        "default_music": "tension",
    },
}


class ClipPlanBatch(BaseModel):
    content_style: ContentStyle = Field(
        default="podcast",
        description="Auto-detected video format: 'podcast' (2+ hosts/guest convo), 'funny_comedy' (comedy/banter/standup/prank), 'livestream_gaming' (live stream/gaming/IRL), 'interview_news' (formal TV/news/business interview), or 'motivational_speech' (stage speech/solo advice).",
    )
    style_reason: str = Field(default="", description="Brief 1-sentence reason for the detected content_style.")
    clips: list[PlannedClip] = Field(default_factory=list)


def _chunk_segments(
    segments: list[dict[str, Any]],
    chunk_seconds: float = 720.0,
    overlap_seconds: float = 45.0,
) -> list[list[dict[str, Any]]]:
    """Split transcript segments into overlapping time windows so Gemini handles long podcasts."""
    if not segments:
        return []

    total_end = float(segments[-1]["end"])
    if total_end <= chunk_seconds:
        return [segments]

    chunks: list[list[dict[str, Any]]] = []
    window_start = 0.0
    while window_start < total_end:
        window_end = window_start + chunk_seconds
        chunk = [s for s in segments if float(s["end"]) >= window_start and float(s["start"]) <= window_end]
        if chunk:
            chunks.append(chunk)
        if window_end >= total_end:
            break
        window_start = max(window_start + 60.0, window_end - overlap_seconds)
    return chunks


def _format_chunk_for_prompt(chunk: list[dict[str, Any]]) -> str:
    lines = []
    for seg in chunk:
        lines.append(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")
    return "\n".join(lines)


def _deduplicate_clips(clips: list[dict[str, Any]], overlap_threshold: float = 0.45) -> list[dict[str, Any]]:
    """Keep highest-scoring clip when two planned clips overlap significantly."""
    sorted_clips = sorted(clips, key=lambda c: float(c.get("viral_score", 0.0)), reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in sorted_clips:
        c_start, c_end = float(cand["start_sec"]), float(cand["end_sec"])
        c_dur = max(0.1, c_end - c_start)
        overlaps = False
        for existing in kept:
            e_start, e_end = float(existing["start_sec"]), float(existing["end_sec"])
            inter = max(0.0, min(c_end, e_end) - max(c_start, e_start))
            if inter / c_dur >= overlap_threshold:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
    return kept


def _heuristic_fallback_plan(
    segments: list[dict[str, Any]],
    rules: dict[str, Any],
    max_clips: int,
) -> list[dict[str, Any]]:
    """Deterministic fallback planner when GEMINI_API_KEY is not configured yet."""
    min_len = int(rules.get("min_clip_seconds", 20) or 20)
    max_len = min(58, int(rules.get("max_clip_seconds", 55) or 55))
    hashtags = " ".join(rules.get("required_hashtags") or ["#shorts"])

    results: list[dict[str, Any]] = []
    idx = 0
    while idx < len(segments) and len(results) < max_clips:
        start = float(segments[idx]["start"])
        end = start
        texts: list[str] = []
        j = idx
        while j < len(segments) and (float(segments[j]["end"]) - start) <= max_len:
            end = float(segments[j]["end"])
            texts.append(segments[j]["text"])
            j += 1
        dur = end - start
        if dur >= min_len:
            hook = (texts[0] if texts else "Watch this moment")[:70]
            results.append(
                {
                    "title": f"{hook[:55]} #shorts",
                    "hook_text": hook,
                    "description": f"{hook}\n\n{hashtags}".strip(),
                    "tags": ["shorts", "clips", "viral"],
                    "start_sec": round(start, 2),
                    "end_sec": round(end, 2),
                    "duration_sec": round(dur, 2),
                    "viral_score": 72.0,
                    "music_mood": "podcast_ambient",
                    "rationale": "Fallback segment slice (configure GEMINI_API_KEY for AI viral selection).",
                    "zoom_cues": [{"at_sec": 2.0, "scale": 1.12, "duration_sec": 1.5, "style": "punch_in"}],
                    "sfx_cues": [{"at_sec": 0.2, "sfx": "whoosh", "volume_db": -6.0}],
                }
            )
            idx = max(j, idx + 1)
        else:
            idx += 1
    return results


def _resolve_audience_hashtags(rules: dict[str, Any]) -> list[str]:
    """
    Derive top-tier / target-country hashtags (#US, #Canada, #UK, #Australia, etc.)
    from campaign rules, falling back to top-tier English audience (#US #Canada)
    unless campaign rules explicitly forbid extra hashtags.
    """
    blob_parts = [
        str(rules.get("campaign_summary") or ""),
        str(rules.get("raw_rules_excerpt") or ""),
        " ".join(str(g) for g in (rules.get("editing_guidelines") or [])),
        " ".join(str(c) for c in (rules.get("target_countries") or [])),
    ]
    blob = " ".join(blob_parts)
    low = blob.lower()

    # Respect strict rules forbidding extra hashtags
    if any(p in low for p in ("no hashtags", "no extra hashtags", "do not add hashtags", "only use these hashtags")):
        return []

    country_patterns: list[tuple[str, str]] = [
        (r"\b(united states|u\.s\.a?\.?|usa|us\s+audience|us\s+only|us/ca|us,|us\b|american?)\b", "#US"),
        (r"\b(canada|canadian|ca\b)\b", "#Canada"),
        (r"\b(united kingdom|u\.k\.|uk\b|britain|british)\b", "#UK"),
        (r"\b(australia|australian|aus\b)\b", "#Australia"),
        (r"\b(new zealand|nz\b)\b", "#NewZealand"),
        (r"\b(germany|german)\b", "#Germany"),
        (r"\b(ireland|irish)\b", "#Ireland"),
    ]

    found: list[str] = []
    # 1. Explicit target_countries list from doc_parser
    for raw_c in (rules.get("target_countries") or []):
        c_str = str(raw_c or "").strip()
        if not c_str:
            continue
        c_low = c_str.lower()
        if "tier 1" in c_low or "top tier" in c_low or "top-tier" in c_low:
            for t in ("#US", "#Canada", "#UK", "#Australia"):
                if t not in found:
                    found.append(t)
            continue
        matched = False
        for pat, tag in country_patterns:
            if re.search(pat, c_low):
                if tag not in found:
                    found.append(tag)
                matched = True
        if not matched:
            clean = re.sub(r"[^A-Za-z0-9]", "", c_str)
            if clean and f"#{clean}" not in found:
                found.append(f"#{clean}")

    # 2. Scan rules text for country / Tier-1 mentions
    if any(k in low for k in ("tier 1", "tier-1", "top tier", "top-tier")):
        for t in ("#US", "#Canada", "#UK", "#Australia"):
            if t not in found:
                found.append(t)
    for pat, tag in country_patterns:
        if re.search(pat, low) and tag not in found:
            found.append(tag)

    # 3. Default top-tier audience hashtags if no specific country was mentioned
    if not found:
        found = ["#US", "#Canada"]

    # Exclude any banned words
    banned_low = {str(b).strip().lower().lstrip("#") for b in (rules.get("banned_words") or []) if str(b).strip()}
    return [t for t in found if t.lstrip("#").lower() not in banned_low][:4]


def plan_viral_clips(
    transcript_path: str | Path,
    campaign_rules: dict[str, Any] | None = None,
    max_clips: int = 6,
    on_progress: Callable[[float, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run chunked Gemini viral clip + zoom/SFX planning over a word-level transcript JSON."""
    data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    segments = data.get("segments", [])
    rules = campaign_rules or {}

    if not segments:
        return []

    if not settings.gemini_api_key:
        return _heuristic_fallback_plan(segments, rules, max_clips)

    min_len = max(12, int(rules.get("min_clip_seconds", 18) or 18))
    max_len = min(59, int(rules.get("max_clip_seconds", 55) or 55))
    required_title_text = str(rules.get("required_title_text") or "").strip()
    required_hashtags = rules.get("required_hashtags") or []
    required_mentions = rules.get("required_mentions") or []
    required_desc_text = str(rules.get("required_description_text") or "").strip()
    campaign_summary = str(rules.get("campaign_summary") or "").strip()
    raw_rules_excerpt = str(rules.get("raw_rules_excerpt") or "").strip()
    sample_style = rules.get("sample_style") if isinstance(rules.get("sample_style"), dict) else None
    banned_words = rules.get("banned_words") or []
    guidelines = rules.get("editing_guidelines") or []
    audience_hashtags = _resolve_audience_hashtags(rules)
    perms = resolve_editing_permissions(rules)

    client = genai.Client(api_key=settings.gemini_api_key)
    chunks = _chunk_segments(segments)
    all_candidates: list[dict[str, Any]] = []

    zoom_instruction = (
        "- Provide 2 to 3 gentle zoom_cues (scale 1.05-1.08, mix of 'slow_push' and 'zoom_out' so faces are never trimmed) and AT MOST 1 to 2 subtle sfx_cues (volume_db around -13.0, spaced >=10s apart). Vary SFX across our 12 sounds (swoosh_soft, blip, ding, click, snap, impact_sub, chime_up, glitch_tick, whoosh, pop, riser, boom) and NEVER repeat the same SFX twice in one clip."
        if perms["allow_zoom_sfx"]
        else "- Campaign rules forbid zooms/SFX: return EMPTY lists for zoom_cues and sfx_cues."
    )
    broll_instruction = (
        "- Provide 1 to 2 tasteful broll_cues (2.0-3.0s each, style='fullscreen') with clean 2-4 word visual search queries matching key places/concepts spoken.\n"
        "- Provide 1 to 2 tasteful popup_cues (1.8-2.4s each, never overlapping broll_cues) timed right when the speaker mentions a notable company, brand, or key entity (e.g. if they say 'Amazon', emit label='Amazon', logo_domain='amazon.com'). Keep it clean and minimal — never spam."
        if perms["allow_broll_overlays"]
        else "- Campaign rules forbid B-roll/overlays: return EMPTY lists for broll_cues and popup_cues."
    )
    music_instruction = (
        "- Pick music_mood that matches the exact emotional tone of THIS clip ('tension' for serious/emotional/dramatic stories, 'hype' for energetic wins/breakthroughs, 'podcast_ambient' for thoughtful business/podcast talk, 'comedy_quirky' for playful banter, or 'none' if raw audio/laughter lands better)."
        if perms["allow_background_music"]
        else "- Campaign rules forbid background music: set music_mood='none' for every clip."
    )

    for chunk_idx, chunk in enumerate(chunks):
        if on_progress:
            pct = (chunk_idx / max(1, len(chunks))) * 95.0
            on_progress(pct, f"Gemini analyzing chunk {chunk_idx + 1} / {len(chunks)}...")
        chunk_text = _format_chunk_for_prompt(chunk)
        prompt = (
            "You are an elite viral YouTube Shorts producer for Content Rewards clipping campaigns.\n"
            f"Analyze transcript chunk {chunk_idx + 1}/{len(chunks)} and:\n"
            "1) First identify the video's content_style ('podcast', 'funny_comedy', 'livestream_gaming', 'interview_news', or 'motivational_speech') and adapt your pacing, music_mood, zooms, B-roll, and popups to fit that style naturally.\n"
            "   - podcast: conversational storytelling, gentle zooms, fullscreen B-roll + brand popups, ambient music.\n"
            "   - funny_comedy: tight comedic timing & punchlines, keep speaker reactions visible (prefer popups over fullscreen B-roll), music_mood='none' so laughter lands cleanly.\n"
            "   - livestream_gaming: energetic stream highlights, avoid B-roll that covers live action, music_mood='none'.\n"
            "   - interview_news: crisp broadcast framing, contextual B-roll & company/entity popups, minimal SFX.\n"
            "   - motivational_speech: cinematic slow_push zooms, inspiring B-roll, tension/hype music.\n"
            "2) Select up to 3 high-retention standalone clips.\n\n"
            "STRICT RULES (MUST FOLLOW 100% FOR TITLE, DESCRIPTION, AND HASHTAGS):\n"
            f"- Campaign summary & core goal: {campaign_summary or 'Create high-retention Shorts matching the campaign rules.'}\n"
            f"- Clip duration MUST be between {min_len} and {max_len} seconds (strictly under 60s for YouTube Shorts/TikTok).\n"
            "- VIRAL RETENTION PLAYBOOK (Hormozi / OpusClip / Ali Abdaal standard):\n"
            "  * IN-MEDIAS-RES HOOK: NEVER start with conversational warmups ('So yeah...', 'Um...', 'Great question', 'Welcome back'). Cut straight to the boldest claim, stark contrast ('Most people do X, top 1% do Y'), dollar figure, or emotional turn!\n"
            "  * SELF-CONTAINED MICRO-STORY: Every clip MUST deliver a complete setup -> tension -> punchline/payoff (bonus points if the ending loops seamlessly back to the opening hook).\n"
            "  * SCROLL-STOPPING `hook_text` (4 to 9 punchy words): Write a sharp curiosity-gap overlay headline (e.g. 'The $10M mistake most founders make') that grounds viewers scrolling on mute.\n"
            "  * ATTENTION RESETS: Place subtle zoom cues on major emotional shifts or key takeaways so no talking-head stretch feels static for >10s.\n"
            f"- Required Title text/name (MUST appear in title): {required_title_text or 'Follow campaign rules below'}\n"
            f"- Required hashtags (MUST appear in description): {required_hashtags}\n"
            f"- Top-tier / target audience hashtags (MUST also include in description for geo targeting): {audience_hashtags}\n"
            f"- Required @mentions (MUST appear in description): {required_mentions}\n"
            f"- Required caption/description text (MUST appear in description): {required_desc_text or 'Follow campaign rules below'}\n"
            f"- Banned words/topics to strictly avoid in title, description, and clip selection: {banned_words}\n"
            f"- Campaign editing & formatting guidelines: {guidelines}\n"
            + (f"- VERBATIM CAMPAIGN RULES (from Web Page / Notion / Google Doc):\n{raw_rules_excerpt[:2200]}\n" if raw_rules_excerpt else "")
            + (
                f"- LEARNED SAMPLE VIDEO STYLE (replicate this look while obeying campaign rules above): "
                f"layout={sample_style.get('layout_style')}, captions={sample_style.get('caption_style')} ({sample_style.get('caption_position')}), "
                f"broll={sample_style.get('uses_broll_overlays')}, popups={sample_style.get('uses_logo_popups')}, "
                f"zoom={sample_style.get('zoom_intensity')}, notes={sample_style.get('pacing_notes')}\n"
                if sample_style
                else ""
            )
            + f"{zoom_instruction}\n"
            f"{broll_instruction}\n"
            f"{music_instruction}\n\n"
            f"TRANSCRIPT:\n{chunk_text}"
        )

        response = generate_content_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClipPlanBatch,
                temperature=0.4,
            ),
            on_retry=(
                (lambda msg: on_progress((chunk_idx / max(1, len(chunks))) * 95.0, msg))
                if on_progress
                else None
            ),
        )
        batch = ClipPlanBatch.model_validate_json(response.text)
        words_all = data.get("words") or []
        detected_style = str(batch.content_style or "podcast")
        style_profile = STYLE_PROFILES.get(detected_style, STYLE_PROFILES["podcast"])
        for clip in batch.clips:
            c_start = float(clip.start_sec)
            c_end = float(clip.end_sec)
            # Snap start/end cleanly to word boundaries, auto-trimming dead-air filler starts
            # ("um", "uh", "so", "yeah", "well") + adding post-roll breathing room so final word is NEVER cut off
            if words_all:
                in_words = [w for w in words_all if float(w["end"]) > c_start and float(w["start"]) < c_end]
                if in_words:
                    _LEADING_FILLERS = {"um", "uh", "uhh", "umm", "erm", "ah", "so", "well", "yeah", "like"}
                    first_idx = 0
                    while first_idx < min(3, len(in_words) - 4):
                        tok = str(in_words[first_idx].get("word") or "").strip(".,!?;:\"' ").lower()
                        if tok in _LEADING_FILLERS and (float(in_words[-1]["end"]) - float(in_words[first_idx + 1]["start"])) >= min_len:
                            first_idx += 1
                        else:
                            break
                    c_start = max(0.0, float(in_words[first_idx]["start"]) - 0.10)
                    c_end = float(in_words[-1]["end"]) + 0.35
            dur = round(c_end - c_start, 2)
            if dur > 59.4:
                c_end = c_start + 59.2
                dur = 59.2
            if dur < min_len or dur > 59.5:
                continue
            item = clip.model_dump()
            item["start_sec"] = round(c_start, 2)
            item["end_sec"] = round(c_end, 2)
            item["duration_sec"] = dur
            item["content_style"] = detected_style
            item["style_profile"] = style_profile
            if sample_style:
                item["sample_style"] = sample_style
            item["editing_permissions"] = perms
            if not perms["allow_zoom_sfx"]:
                item["zoom_cues"] = []
                item["sfx_cues"] = []
            else:
                # Apply style-specific zoom & subtle SFX caps
                max_z = float(style_profile["max_zoom"])
                for zc in item.get("zoom_cues") or []:
                    zc["scale"] = min(max_z, float(zc.get("scale", 1.07)))
                max_sfx = int(style_profile["max_sfx"])
                sfx_db = float(style_profile["sfx_db"])
                filtered_sfx: list[dict[str, Any]] = []
                for s in sorted(item.get("sfx_cues") or [], key=lambda x: float(x.get("at_sec", 0.0))):
                    st = float(s.get("at_sec", 0.0))
                    if not filtered_sfx or (st - float(filtered_sfx[-1]["at_sec"])) >= 10.0:
                        s["volume_db"] = min(sfx_db, float(s.get("volume_db", sfx_db)))
                        filtered_sfx.append(s)
                    if len(filtered_sfx) >= max_sfx:
                        break
                item["sfx_cues"] = filtered_sfx
            if not perms["allow_background_music"]:
                item["music_mood"] = "none"
            if not perms["allow_broll_overlays"]:
                item["broll_cues"] = []
                item["popup_cues"] = []
            else:
                if not style_profile["allow_fullscreen_broll"]:
                    item["broll_cues"] = []
                if not style_profile["allow_popups"]:
                    item["popup_cues"] = []
            # Hard-enforce required title text, description text, @mentions, and #hashtags from campaign rules
            title = str(item.get("title") or "").strip()
            if required_title_text and required_title_text.lower() not in title.lower():
                candidate_title = f"{title} | {required_title_text}"
                title = candidate_title[:95] if len(candidate_title) <= 95 else f"{required_title_text}: {title}"[:95]
            item["title"] = title

            desc = str(item.get("description") or "").strip()
            if required_desc_text and required_desc_text.lower() not in desc.lower():
                desc = f"{desc}\n{required_desc_text}".strip()
            for mention in required_mentions:
                m = str(mention or "").strip()
                if not m:
                    continue
                if not m.startswith("@") and " " not in m and "http" not in m.lower():
                    m = f"@{m}"
                if m.lower() not in desc.lower():
                    desc = f"{desc} {m}".strip()
            for tag in [*required_hashtags, *audience_hashtags]:
                t_raw = str(tag or "").strip()
                if not t_raw:
                    continue
                # Auto-prefix '#' only for single-token hashtags; keep multi-word required phrases verbatim
                t_fmt = t_raw if (t_raw.startswith("#") or " " in t_raw) else f"#{t_raw}"
                if t_raw.lower() not in desc.lower() and t_fmt.lower() not in desc.lower():
                    desc = f"{desc} {t_fmt}".strip()
            item["description"] = desc

            # Mirror required + audience hashtags into YouTube tags list too
            tags_list = [str(x).strip().lstrip("#") for x in (item.get("tags") or []) if str(x).strip()]
            for tag in [*required_hashtags, *audience_hashtags]:
                clean_t = str(tag or "").strip().lstrip("#")
                if clean_t and clean_t.lower() not in {x.lower() for x in tags_list}:
                    tags_list.append(clean_t)
            item["tags"] = tags_list[:15]
            all_candidates.append(item)

    deduped = _deduplicate_clips(all_candidates)
    return deduped[:max_clips]
