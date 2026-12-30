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
from modules.channel_presets import get_channel_preset
from modules.doc_parser import sanitize_required_description_text
from modules.gemini_client import generate_content_with_fallback
from modules.growth_presets import (
    CONTENT_PRESETS,
    MODE_PROFILES,
    MOOD_PROFILES,
    resolve_mode_profile,
    resolve_mood_profile,
    resolve_preset_profile,
)


class ZoomCue(BaseModel):
    at_sec: float = Field(description="Seconds from start of this clip (relative timestamp).")
    scale: float = Field(default=1.10, ge=1.02, le=1.12, description="Smooth punch-in zoom factor (1.06-1.12).")
    duration_sec: float = Field(default=2.0, ge=0.5, le=6.0, description="Duration of zoom effect.")
    style: Literal["punch_in", "zoom_out", "slow_push", "reset"] = Field(default="punch_in")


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


class SubSegment(BaseModel):
    start_sec: float = Field(description="Absolute start timestamp in source video (seconds).")
    end_sec: float = Field(description="Absolute end timestamp in source video (seconds).")


class StatCallout(BaseModel):
    at_sec: float = Field(description="Relative timestamp (seconds from clip start) when this number/stat is spoken.")
    text: str = Field(description="Short punchy stat or headline (e.g. '$10M', '99%', '3 Steps', '10X'). Max 14 chars.")
    subtext: str = Field(default="", description="Optional tiny 1-3 word context label (e.g. 'Per Year', 'Fail Rate').")
    duration_sec: float = Field(default=2.0, ge=1.2, le=3.0)


class DepthBeat(BaseModel):
    at_sec: float = Field(description="Relative timestamp (seconds from clip start). Beat 1 opening hook: 0.2s; Beat 2 climax/stat: mid-clip.")
    duration_sec: float = Field(default=2.6, ge=2.0, le=3.4, description="Duration in seconds (2.2-3.2s recommended).")
    text: str = Field(description="Ultra-short punchy uppercase headline placed behind speaker: 2-3 words for opening hook (e.g. '99% FAIL', '$10M SECRET', 'STOP WAITING') or 1-2 words/stat for climax (e.g. 'DISCIPLINE', '$500K', 'NO EXCUSES').")
    color_style: Literal["white", "accent"] = Field(default="white", description="'white' for bold clean headline or 'accent' for preset accent highlight.")


class WordFix(BaseModel):
    i: int = Field(description="Exact 0-based index of the misspelled word in the input list.")
    w: str = Field(description="Corrected spelling of that single word token (preserving punctuation).")


class ProofreadResult(BaseModel):
    fixes: list[WordFix] = Field(default_factory=list, description="ONLY words that need spelling/proper-noun/tech-term fixes.")


class ClipMetadataResult(BaseModel):
    title: str = Field(
        description="Punchy, natural casual American English YouTube Shorts / TikTok title (40-60 characters, curiosity hook, NO ALL-CAPS spam, NO robotic AI phrasing)."
    )
    description: str = Field(
        description="1-2 short natural lines about the clip (mentioning speaker/topic for SEO) + a short engagement question + 3-5 targeted niche/topic hashtags at the end (NO #fyp/#foryou/#viral/#trending/#USA/#America)."
    )


BANNED_SPAM_HASHTAGS: set[str] = {
    "fyp",
    "foryou",
    "foryoupage",
    "viral",
    "viralshorts",
    "trending",
    "usa",
    "america",
}

PRESET_COPY_VOICES: dict[str, str] = {
    "podcast": "Conversational, candid US podcast clip tone — sounds like a real listener sharing a standout moment (e.g. 'He didn't hold back on why most deals fall apart').",
    "value": "Sharp, grounded US business/finance tone — clear practical takeaway without cheesy guru hype (e.g. 'The one hiring rule that saved his company millions').",
    "hype": "Punchy, real US discipline/mindset tone — gritty and authentic, zero cringe buzzwords (e.g. 'Why nobody talks about the boring side of winning').",
    "curiosity": "Intriguing, casual US explainer tone — sparks genuine curiosity without clickbait (e.g. 'The strange reason your brain hates starting hard tasks').",
}


def extract_speaker_context(video_title: str = "", channel_name: str = "") -> str:
    """
    Build a concise explicit speaker/show context string from the source video title & channel
    so Gemini never writes vague placeholders like 'the guest' or confuses host with guest.
    """
    t = re.sub(r"\s+", " ", (video_title or "")).strip()
    ch = re.sub(r"\s+", " ", (channel_name or "")).strip()
    known_hosts = {
        "diary of a ceo": "Steven Bartlett (Host)",
        "doac": "Steven Bartlett (Host)",
        "joe rogan": "Joe Rogan (Host)",
        "jre": "Joe Rogan (Host)",
        "modern wisdom": "Chris Williamson (Host)",
        "lex fridman": "Lex Fridman (Host)",
        "huberman lab": "Andrew Huberman (Host)",
        "flagrant": "Andrew Schulz (Host)",
        "shawn ryan": "Shawn Ryan (Host)",
        "patrick bet-david": "Patrick Bet-David (Host)",
        "pbd podcast": "Patrick Bet-David (Host)",
        "impaulsive": "Logan Paul (Host)",
        "theo von": "Theo Von (Host)",
        "my first million": "Sam Parr & Shaan Puri (Hosts)",
        "all-in": "Chamath, Jason, Sacks & Friedberg (Hosts)",
        "iced coffee hour": "Graham Stephan & Jack Selby (Hosts)",
    }
    combined = f"{t} {ch}".lower()
    detected_host = ""
    for kw, host_label in known_hosts.items():
        if kw in combined:
            detected_host = host_label
            break

    parts: list[str] = []
    if t:
        parts.append(f"Video Title: {t}")
    if ch:
        parts.append(f"Channel: {ch}")
    if detected_host:
        parts.append(f"Podcast Host: {detected_host}")
    return " | ".join(parts)


def _human_metadata_rules_block(preset_key: str | None = None, speaker_context: str = "") -> str:
    pk = str(preset_key or "podcast").strip().lower()
    voice = PRESET_COPY_VOICES.get(pk, PRESET_COPY_VOICES["podcast"])
    spk_rule = (
        f"- SPEAKER ATTRIBUTION (STRICT — {speaker_context}): Identify the exact speaker(s) from the source video title/channel. "
        "NEVER write generic placeholders like 'the guest', 'the host', or 'this speaker' when their real name is known, "
        "and NEVER confuse the podcast host with a guest. Always include the main speaker's full name naturally in the title "
        "OR the first sentence of the description AND in the hashtags for US topic discovery.\n"
        if speaker_context
        else (
            "- SPEAKER ATTRIBUTION: If a real speaker name is mentioned in the video title or transcript, use their actual name "
            "(never vague 'the guest' or 'this speaker') and include it naturally in the description and hashtags.\n"
        )
    )
    return (
        "TITLE & DESCRIPTION RULES (NATURAL HUMAN US ENGLISH — STRICT):\n"
        f"- VOICE ({pk.upper()}): {voice}\n"
        f"{spk_rule}"
        "- `title`: Strictly 40–60 characters. Punchy curiosity hook in casual American English. "
        "NO ALL-CAPS spam (normal sentence case or light title case only; acronyms like CEO/AI/US are fine). No hashtags in title.\n"
        "- `description`: 1–2 short, natural lines about what happens in the clip (mentioning the speaker/topic naturally for SEO) "
        "+ 1 short casual engagement question (e.g. 'Would you agree with this?' or 'Do you think he's right?') "
        "+ 3–5 targeted niche/topic hashtags at the very end (e.g. '#tysonfury #boxingmindset #entrepreneurship #shorts').\n"
        "- BANNED ROBOTIC AI PHRASES (NEVER USE): 'shares the incredible story', 'reveals staggering details', "
        "'in this video', 'ultimate guide', 'dives deep into', 'breaks down the shocking truth', 'you won\\'t believe'.\n"
        "- BANNED SPAM HASHTAGS (NEVER USE): #fyp, #foryou, #foryoupage, #viral, #viralshorts, #trending, #USA, #America.\n"
    )


def _sanitize_human_metadata(
    title: str,
    description: str,
    *,
    required_hashtags: list[str] | None = None,
) -> tuple[str, str]:
    """Strip banned spam hashtags (unless explicitly required by a campaign) and tame ALL-CAPS title spam."""
    req_low = {str(x).strip().lower().lstrip("#") for x in (required_hashtags or []) if str(x).strip()}
    blocked = BANNED_SPAM_HASHTAGS - req_low

    t = re.sub(r"\s+", " ", (title or "")).strip()
    # Soften full ALL-CAPS titles (preserve genuine short acronyms only)
    alpha_chars = [c for c in t if c.isalpha()]
    if len(alpha_chars) >= 8 and sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) > 0.72:
        acronyms = {"AI", "CEO", "CFO", "CTO", "COO", "US", "UK", "EU", "TV", "VC", "IQ", "ROI", "IPO", "MBA", "GDP", "FBI", "CIA", "NFL", "NBA", "UFC", "DIY", "NFT", "SaaS"}
        words = t.split()
        fixed_words = [
            w if re.sub(r"[^A-Za-z]", "", w) in acronyms else (w.capitalize() if idx == 0 else w.lower())
            for idx, w in enumerate(words)
        ]
        t = " ".join(fixed_words)
    # Remove any accidental hashtags from title
    t = re.sub(r"(?<!\w)#[A-Za-z0-9_]+", "", t).strip()
    t = re.sub(r"\s{2,}", " ", t).strip()

    d = (description or "").strip()

    def _strip_spam_tag(m: re.Match[str]) -> str:
        tok = m.group(0)[1:].lower()
        return "" if tok in blocked else m.group(0)

    d = re.sub(r"(?<!\w)#[A-Za-z0-9_]+", _strip_spam_tag, d)
    d = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in d.splitlines()).strip()
    d = re.sub(r"\n{3,}", "\n\n", d)
    return t, d


def regenerate_clip_metadata(
    *,
    clip_transcript: str,
    video_title: str = "",
    campaign_name: str = "",
    preset_key: str = "podcast",
    current_title: str = "",
    campaign_rules: dict[str, Any] | None = None,
    platform: str = "youtube",
    is_manual_clip: bool = True,
) -> dict[str, str]:
    """
    Fast text-only Gemini call that refreshes ONLY `title` and `description` (with hashtags)
    in natural, human-sounding American English without re-rendering the video.
    """
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    rules = campaign_rules or {}
    pk = str(preset_key or "podcast").strip().lower()
    if pk not in PRESET_COPY_VOICES:
        pk = "podcast"

    req_title = str(rules.get("required_title_text") or "").strip()
    req_desc = sanitize_required_description_text(str(rules.get("required_description_text") or ""))
    forbid_hashtags = bool(rules.get("forbid_hashtags", False))
    forbid_mentions = bool(rules.get("forbid_mentions", False))
    req_hashtags = [] if forbid_hashtags else [str(x).strip() for x in (rules.get("required_hashtags") or []) if str(x).strip()]
    mbp = rules.get("required_mentions_by_platform") if isinstance(rules.get("required_mentions_by_platform"), dict) else {}
    plat_mentions = [str(m).strip() for m in (mbp.get(platform.lower()) or []) if str(m).strip()]
    req_mentions = [] if forbid_mentions else (plat_mentions or [str(m).strip() for m in (rules.get("required_mentions") or []) if str(m).strip()])

    cr_constraints = ""
    if not is_manual_clip:
        if req_title:
            cr_constraints += f"- Must include in title: {req_title}\n"
        if req_desc:
            cr_constraints += f"- Must include in description: {req_desc}\n"
        if req_hashtags:
            cr_constraints += f"- Required hashtags: {req_hashtags}\n"
        if req_mentions:
            cr_constraints += f"- Required @mentions: {req_mentions}\n"
        if forbid_hashtags:
            cr_constraints += "- STRICT: Do NOT include ANY #hashtags.\n"
        if forbid_mentions:
            cr_constraints += "- STRICT: Do NOT include ANY @mentions.\n"
        if rules.get("no_clickbait"):
            cr_constraints += "- STRICT: Stay 100% truthful to what was actually said; zero clickbait.\n"

    spk_ctx = extract_speaker_context(video_title=video_title, channel_name=campaign_name)
    prompt = (
        "Write a fresh, natural YouTube Shorts / TikTok `title` and `description` (with targeted hashtags at the end) "
        "for this short video clip. Return ONLY `title` and `description`.\n\n"
        f"{_human_metadata_rules_block(pk, speaker_context=spk_ctx)}\n"
        + (f"CAMPAIGN CONSTRAINTS:\n{cr_constraints}\n" if cr_constraints else "")
        + f"SOURCE VIDEO / TOPIC: {spk_ctx or video_title or campaign_name or 'Short clip'}\n"
        + (f"PREVIOUS TITLE (write a fresh, noticeably better angle): {current_title}\n" if current_title else "")
        + f"\nSPOKEN CLIP TRANSCRIPT:\n{(clip_transcript or '')[:3500]}\n"
    )

    resp = generate_content_with_fallback(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ClipMetadataResult,
            temperature=0.75,
        ),
    )
    res = ClipMetadataResult.model_validate_json(resp.text)
    title = (res.title or "").strip()
    desc = (res.description or "").strip()

    title, desc = _sanitize_human_metadata(title, desc, required_hashtags=req_hashtags)
    if not is_manual_clip:
        if req_title and req_title.lower() not in title.lower():
            cand = f"{title} | {req_title}"
            title = cand[:95] if len(cand) <= 95 else f"{req_title}: {title}"[:95]
        if req_desc and req_desc.lower() not in desc.lower():
            desc = f"{desc}\n{req_desc}".strip()
        title, desc = enforce_strict_tags_and_mentions(
            title,
            desc,
            rules,
            platform=platform,
            audience_hashtags=None,
        )
    return {"title": title[:100], "description": desc}


class PlannedClip(BaseModel):
    title: str = Field(description="Punchy 40-60 char casual American English curiosity hook (no ALL-CAPS spam, no robotic AI phrases, no hashtags).")
    hook_text: str = Field(description="Opening 2-second hook line to verify strong retention.")
    hook_banner_text: str = Field(default="", description="Punchy 3-6 word top hook banner shown for first 3.5s (e.g. 'How He Made $10M').")
    description: str = Field(description="1-2 short natural US-English lines (mentioning speaker/topic for SEO) + a short engagement question + 3-5 targeted niche hashtags at the end (no #fyp/#foryou/#viral/#trending/#USA/#America).")
    tags: list[str] = Field(default_factory=list, description="5-10 relevant Shorts hashtags/tags.")
    emphasis_words: list[str] = Field(default_factory=list, description="4-10 exact power words/numbers spoken in this clip to highlight larger & bolder in subtitles.")
    zoom_beats: list[float] = Field(default_factory=list, description="Relative timestamps (seconds from clip start, every 5-7s on punchlines/emphasis) for smooth 1.0x->1.12x punch-in zooms & soft pop SFX.")
    start_sec: float = Field(description="Absolute start timestamp in source video (seconds).")
    end_sec: float = Field(description="Absolute end timestamp in source video (seconds).")
    sub_segments: list[SubSegment] = Field(
        default_factory=list,
        description="Optional: ONLY use 2 tight sub-segments when skipping a boring 8-15s tangent in the middle of a great story; otherwise leave empty.",
    )
    stat_callouts: list[StatCallout] = Field(
        default_factory=list,
        description="Optional 1-3 crisp stat badges (e.g. '$10M', '99%', '3 Steps') timed when the speaker says key numbers/metrics.",
    )
    depth_beats: list[DepthBeat] = Field(
        default_factory=list,
        description="Optional 1-2 cinema 'Text Behind Speaker' beats (2.2-3.2s each): Beat 1 opening hook (0.2s-3.0s, 2-3 punchy words like '99% FAIL', '$10M SECRET') and Beat 2 mid-clip climax/stat (1-2 words like 'DISCIPLINE', '$500K').",
    )
    viral_score: float = Field(ge=0.0, le=100.0, description="Predicted retention/virality score 0-100 (or 10x the 1-10 score; clips < 70/100 are skipped in Channel Growth Mode).")
    viral_score_10: float = Field(default=8.0, ge=1.0, le=10.0, description="Retention/virality score on a strict 1-10 scale (only clips >= 7.0 pass Growth Mode quality bar).")
    resolved_preset: Literal["podcast", "value", "hype", "curiosity"] = Field(default="podcast", description="Best generic content preset for this clip: podcast | value | hype | curiosity.")
    resolved_mood: Literal["dark", "hype", "clean", "curious", "raw"] = Field(default="dark", description="Best per-clip mood: dark | hype | clean | curious | raw.")
    resolved_mode: Literal["viral", "clean_pro", "story", "raw"] = Field(default="viral", description="Best per-clip editing mode: viral | clean_pro | story | raw.")
    music_mood: Literal[
        "tension",
        "hype",
        "podcast_ambient",
        "comedy_quirky",
        "emotional",
        "cinematic_story",
        "none",
    ] = Field(default="podcast_ambient")
    rationale: str = Field(default="", description="Why this moment will hold >80% retention (Hook -> Tension/Value -> Clean Payoff).")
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


class AutoAnalysisResult(BaseModel):
    resolved_preset: Literal["podcast", "value", "hype", "curiosity"] = Field(
        default="podcast",
        description="Best overall Content Preset for this video: podcast (conversation/interview), value (actionable money/business/tips), hype (motivation/discipline/grit), curiosity (facts/science/psychology/explainer).",
    )
    resolved_mood: Literal["dark", "hype", "clean", "curious", "raw"] = Field(
        default="dark",
        description="Best default Mood for this video: dark (cinematic/dramatic), hype (energetic/punchy), clean (calm/balanced), curious (tech/science/cool), raw (authentic/no music).",
    )
    resolved_mode: Literal["viral", "clean_pro", "story", "raw"] = Field(
        default="viral",
        description="Best default Editing Mode: viral (fast jump-cuts + banner + zooms + B-roll), clean_pro (polish + split-screen + light trims), story (no jump-cuts, dramatic pacing), raw (authentic, minimal edits).",
    )
    reasoning: str = Field(
        default="",
        description="Concise 1-sentence explanation for why this Preset / Mood / Mode fits the video.",
    )


def analyze_source_for_auto_settings(
    video_title: str,
    transcript_path: str | Path,
    *,
    requested_preset: str = "auto",
    requested_mood: str = "auto",
    requested_mode: str = "auto",
) -> dict[str, str]:
    """
    Auto-Analyze Engine: inspects video title + full faster-whisper transcript BEFORE cutting clips
    to resolve any 'auto' Preset / Mood / Mode selectors and provide concise reasoning for Worker Logs.
    User-locked (non-'auto') selections are ALWAYS respected verbatim.
    """
    req_p = (requested_preset or "auto").strip().lower()
    req_m = (requested_mood or "auto").strip().lower()
    req_md = (requested_mode or "auto").strip().lower()

    # If user explicitly locked all 3 selectors, no AI call needed!
    if req_p in CONTENT_PRESETS and req_m in MOOD_PROFILES and req_md in MODE_PROFILES:
        return {
            "resolved_preset": req_p,
            "resolved_mood": req_m,
            "resolved_mode": req_md,
            "reasoning": "All 3 selectors locked manually by user.",
        }

    # Load full transcript text (compressing evenly if > 14,000 chars so Gemini sees start, middle & end)
    tr_text = ""
    try:
        data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
        segs = data.get("segments") or []
        full_lines = [str(s.get("text") or "").strip() for s in segs if str(s.get("text") or "").strip()]
        joined = " ".join(full_lines)
        if len(joined) <= 14000:
            tr_text = joined
        else:
            # Sample beginning, middle, and end evenly so full arc is captured
            tr_text = f"{joined[:5000]}\n[...]\n{joined[len(joined)//2 - 2000 : len(joined)//2 + 2000]}\n[...]\n{joined[-4500:]}"
    except Exception:
        tr_text = ""

    # Deterministic fallback if Gemini API key is not configured
    if not settings.gemini_api_key:
        low = f"{video_title} {tr_text[:4000]}".lower()
        auto_p = "podcast"
        if any(k in low for k in ("money", "income", "business", "invest", "profit", "revenue", "strategy", "side hustle")):
            auto_p = "value"
        elif any(k in low for k in ("discipline", "work ethic", "obsessed", "grind", "mindset", "never give up", "comeback")):
            auto_p = "hype"
        elif any(k in low for k in ("science", "brain", "psychology", "did you know", "study shows", "experiment", "history")):
            auto_p = "curiosity"
        p_prof = CONTENT_PRESETS[auto_p]
        return {
            "resolved_preset": req_p if req_p in CONTENT_PRESETS else auto_p,
            "resolved_mood": req_m if req_m in MOOD_PROFILES else p_prof["default_mood"],
            "resolved_mode": req_md if req_md in MODE_PROFILES else p_prof["default_mode"],
            "reasoning": "Heuristic fallback (GEMINI_API_KEY not configured).",
        }

    prompt = (
        "You are an expert short-form video strategist analyzing a full video BEFORE clipping.\n"
        "Read the video title and transcript below, then select the ideal generic Preset, Mood, and Editing Mode.\n\n"
        f"VIDEO TITLE: {video_title or 'Untitled Video'}\n"
        f"USER REQUESTED: Preset={req_p}, Mood={req_m}, Mode={req_md} (keep any non-'auto' choice fixed).\n\n"
        "CHOICES:\n"
        "- Preset:\n"
        "  * podcast: Podcasts, interviews, 2-person conversations, storytelling & debates\n"
        "  * value: Actionable money, finance, business, career, or skill frameworks\n"
        "  * hype: Work ethic, grit, obsession, discipline, comeback motivation\n"
        "  * curiosity: Facts, science, psychology, tech, history, 'did you know' explainers\n"
        "- Mood:\n"
        "  * dark: Moody cinematic stories, serious confessions, intense drama\n"
        "  * hype: High-energy motivation, punchy breakthroughs, fast rants\n"
        "  * clean: Balanced calm business/advice/educational tone\n"
        "  * curious: Cool tech/science/fact discovery energy\n"
        "  * raw: Authentic natural voice, comedy/banter where music hurts timing\n"
        "- Mode:\n"
        "  * viral: Retention max — fast jump-cuts (>0.35s), 3.5s hook banner, punch-in zooms, B-roll, SFX\n"
        "  * clean_pro: Broadcast polish — light pause trim (>0.60s), 2-speaker split-screen, subtle zooms, no B-roll\n"
        "  * story: Dramatic storytelling — NO jump-cuts (preserve pauses), slow climax zoom-ins\n"
        "  * raw: Authentic minimal — NO jump-cuts, NO banner, NO B-roll/SFX\n\n"
        f"TRANSCRIPT EXCERPT:\n{tr_text[:13500]}"
    )

    try:
        resp = generate_content_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AutoAnalysisResult,
                temperature=0.2,
            ),
        )
        res = AutoAnalysisResult.model_validate_json(resp.text)
        final_p = req_p if req_p in CONTENT_PRESETS else res.resolved_preset
        final_m = req_m if req_m in MOOD_PROFILES else res.resolved_mood
        final_md = req_md if req_md in MODE_PROFILES else res.resolved_mode
        return {
            "resolved_preset": final_p,
            "resolved_mood": final_m,
            "resolved_mode": final_md,
            "reasoning": (res.reasoning or "").strip()[:260],
        }
    except Exception as exc:
        fallback_p = req_p if req_p in CONTENT_PRESETS else "podcast"
        p_prof = CONTENT_PRESETS[fallback_p]
        return {
            "resolved_preset": fallback_p,
            "resolved_mood": req_m if req_m in MOOD_PROFILES else p_prof["default_mood"],
            "resolved_mode": req_md if req_md in MODE_PROFILES else p_prof["default_mode"],
            "reasoning": f"Auto-analyze fallback ({str(exc)[:100]})",
        }


def proofread_clip_words(
    clip_words: list[dict[str, Any]],
    video_title: str = "",
) -> list[dict[str, Any]]:
    """
    Lightweight Gemini subtitle proofreader:
    Spell-checks proper nouns, creator names, accent mishearings (e.g. British/regional accents
    & number confusions like '14' vs '40', 'been' vs 'Ben', 'left' vs 'lift'), and finance/tech terms
    using `video_title` + speaker context as reference. Returns ONLY sparse index replacements
    `[{"i": idx, "w": "Fixed"}]`, guaranteeing 100% exact word-level timestamp alignment with zero drift.
    """
    cleaned = [
        {"word": str(w.get("word") or "").strip(), "start": float(w["start"]), "end": float(w["end"])}
        for w in (clip_words or [])
        if str(w.get("word") or "").strip()
    ]
    if not cleaned or not settings.gemini_api_key or len(cleaned) > 350:
        return cleaned

    spk_ctx = extract_speaker_context(video_title=video_title)
    indexed = [{"i": idx, "w": item["word"]} for idx, item in enumerate(cleaned)]
    prompt = (
        "You are a precision subtitle proofreader for a short-form video clip.\n"
        f"SOURCE CONTEXT (names/brands/topics): {spk_ctx or video_title or 'Unknown'}\n\n"
        "TASK:\n"
        "- Inspect the indexed speech-to-text word list below and read it aloud as natural English.\n"
        "- Fix CLEAR Whisper speech-to-text mishearings (pay special attention to UK / Northern English / Irish / Australian / regional accents & fast speech):\n"
        "  1) Proper nouns, host/guest/celebrity names, brand names (e.g. 'Mr. Beast'->'MrBeast', 'N vidia'->'Nvidia', "
        "'Louis Through'->'Louis Theroux', 'Vladimir Klitschko'->'Wladimir Klitschko', 'been'->'Ben' when referring to a person).\n"
        "  2) Regional / British / Northern UK dialect & homophone/number errors that corrupt sentence meaning "
        "(e.g. 'me hiding shyness'->'me height and size', 'round at my'->'round it. My', 'and I\\'m both'->'on Friday', "
        "'left off my shoulders'->'lift', '14 a row' when next words say '40th fight'->'40', "
        "'everyone arms'->'every one of \\'em', 'what a fun'->'would have done', 'camera canvas'->'off the canvas').\n"
        "  3) Missing contractions/apostrophes ('nothings'->'nothing\\'s', 'dont'->'don\\'t') and finance/business/tech terms ('S&P', 'ChatGPT', 'SaaS', 'EBITDA').\n"
        "- STRICT RULES: NEVER rewrite grammar, NEVER add or remove indices, NEVER change words that already make sense.\n"
        "- Return ONLY the changed indices in `fixes` (empty list if everything looks accurate).\n\n"
        f"WORDS JSON:\n{json.dumps(indexed, ensure_ascii=False)}"
    )
    try:
        resp = generate_content_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ProofreadResult,
                temperature=0.0,
            ),
        )
        res = ProofreadResult.model_validate_json(resp.text)
        for fix in res.fixes:
            if 0 <= fix.i < len(cleaned):
                new_tok = (fix.w or "").strip()
                if new_tok and len(new_tok) <= 42:
                    cleaned[fix.i]["word"] = new_tok
    except Exception:
        pass
    return cleaned


_SENTENCE_END_CHARS = (".", "!", "?")
_LEADING_FILLERS = {"um", "uh", "uhh", "umm", "erm", "ah", "so", "well", "yeah", "like", "and", "but"}
# Words that NEVER validly end a complete spoken sentence/clause
_INCOMPLETE_TRAILING_WORDS = {
    "like", "and", "but", "because", "so", "or", "that", "which", "who", "when", "where",
    "if", "to", "of", "in", "on", "at", "for", "with", "from", "by", "as", "into", "about",
    "the", "a", "an", "my", "your", "his", "her", "our", "their", "this", "these", "those",
    "are", "is", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "can", "may", "might", "just", "very", "really",
    "um", "uh", "uhh", "umm", "erm",
}
_CUE_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "have", "they",
    "were", "been", "into", "about", "what", "when", "where", "which", "their",
    "there", "would", "could", "should", "just", "than", "then", "them", "very",
    "over", "more", "most", "some", "only", "also", "here", "after", "before",
    "years", "year", "time", "days", "day", "row", "top", "best", "ever", "real",
}


def _snap_clip_to_sentence_boundaries(
    words_all: list[dict[str, Any]],
    c_start: float,
    c_end: float,
    min_len: float,
    max_len: float = 58.6,
) -> tuple[float, float]:
    """
    Snap Gemini's raw [c_start, c_end] strictly to clean sentence boundaries so clips
    NEVER start mid-sentence or cut off mid-word / mid-thought / on a dangling interviewer question.
    """
    if not words_all:
        return round(max(0.0, c_start), 2), round(c_end, 2)

    n = len(words_all)

    def _is_sentence_start(idx: int) -> bool:
        if idx <= 0:
            return True
        prev_w = str(words_all[idx - 1].get("word") or "").strip()
        if prev_w.endswith(_SENTENCE_END_CHARS):
            return True
        gap = float(words_all[idx]["start"]) - float(words_all[idx - 1]["end"])
        return gap >= 0.35

    def _is_sentence_end(idx: int) -> bool:
        if idx >= n - 1:
            return True
        cur_w = str(words_all[idx].get("word") or "").strip()
        cur_clean = cur_w.strip(".,!?;:\"'()[] ").lower()
        # Hard guard: NEVER treat a trailing conjunction/preposition/incomplete word ("are like", "and", "but") as a sentence end!
        if cur_clean in _INCOMPLETE_TRAILING_WORDS:
            return False
        gap = float(words_all[idx + 1]["start"]) - float(words_all[idx]["end"])
        if cur_w.endswith(_SENTENCE_END_CHARS):
            # Prefer a natural pause >= 0.20s or clean sentence break
            return gap >= 0.15 or (idx + 1 < n and str(words_all[idx + 1].get("word") or "")[:1].isupper())
        return gap >= 0.65

    def _is_strong_sentence_end(idx: int) -> bool:
        """Terminal punctuation (., ?, !) followed by a pause >= 0.25s and NOT an incomplete clause."""
        if idx >= n - 1:
            return True
        cur_w = str(words_all[idx].get("word") or "").strip()
        cur_clean = cur_w.strip(".,!?;:\"'()[] ").lower()
        if cur_clean in _INCOMPLETE_TRAILING_WORDS:
            return False
        gap = float(words_all[idx + 1]["start"]) - float(words_all[idx]["end"])
        return cur_w.endswith(_SENTENCE_END_CHARS) and gap >= 0.25

    # 1) Find the word index closest to c_start and c_end
    start_idx = 0
    for i, w in enumerate(words_all):
        if float(w["end"]) > c_start:
            start_idx = i
            break
    end_idx = n - 1
    for i in range(n - 1, -1, -1):
        if float(words_all[i]["start"]) < c_end:
            end_idx = i
            break
    if end_idx <= start_idx:
        return round(max(0.0, c_start), 2), round(c_end, 2)

    # 2) Snap start_idx to nearest clean sentence start within [-3.0s, +4.0s]
    best_start = start_idx
    best_start_dist = 1e9
    for i in range(max(0, start_idx - 18), min(end_idx - 4, start_idx + 20) + 1):
        t_i = float(words_all[i]["start"])
        if t_i < c_start - 3.0 or t_i > c_start + 4.0:
            continue
        if _is_sentence_start(i):
            # Ensure remaining clip length still meets min_len
            if (float(words_all[end_idx]["end"]) - t_i) < (min_len - 2.0):
                continue
            dist = abs(t_i - c_start)
            if dist < best_start_dist:
                best_start_dist = dist
                best_start = i

    # Skip leading filler words right at the snapped start
    while best_start < min(end_idx - 4, best_start + 3):
        tok = str(words_all[best_start].get("word") or "").strip(".,!?;:\"' ").lower()
        if tok in _LEADING_FILLERS and (float(words_all[end_idx]["end"]) - float(words_all[best_start + 1]["start"])) >= min_len:
            best_start += 1
        else:
            break

    # 3) Snap end_idx FORWARD (up to +7.5s, keeping total <= max_len) to finish the final sentence cleanly!
    #    Prefer a strong sentence end (terminal . ? ! + pause >= 0.25s); NEVER stop on an incomplete clause ("are like", "and", "but").
    start_t_ref = float(words_all[best_start]["start"])
    best_end = end_idx
    if not _is_strong_sentence_end(end_idx):
        found_fwd = False
        first_soft_end = -1
        for j in range(end_idx, min(n, end_idx + 45)):
            t_end_j = float(words_all[j]["end"])
            if (t_end_j - float(words_all[end_idx]["end"])) > 7.5:
                break
            if (t_end_j - start_t_ref) > (max_len - 0.35):
                break
            if _is_strong_sentence_end(j):
                best_end = j
                found_fwd = True
                break
            if first_soft_end == -1 and _is_sentence_end(j):
                first_soft_end = j
        if not found_fwd and first_soft_end != -1:
            best_end = first_soft_end
            found_fwd = True
        if not found_fwd:
            # Couldn't extend forward without exceeding max_len -> trim back to previous complete sentence end
            for j in range(end_idx, max(best_start + 5, end_idx - 30), -1):
                if _is_sentence_end(j) and (float(words_all[j]["end"]) - start_t_ref) >= min_len:
                    best_end = j
                    break

    # Final safety pass: if best_end STILL lands on a forbidden incomplete trailing word, walk back to the previous sentence end
    if str(words_all[best_end].get("word") or "").strip(".,!?;:\"'()[] ").lower() in _INCOMPLETE_TRAILING_WORDS:
        for j in range(best_end - 1, max(best_start + 5, best_end - 25), -1):
            if _is_sentence_end(j) and (float(words_all[j]["end"]) - start_t_ref) >= max(10.0, min_len - 3.0):
                best_end = j
                break

    # 4) Anti-dangling-interviewer-question guard:
    # If the clip ends with a short trailing question/fragment (<= 9 words after the previous '.' or '!')
    # that ends in '?' or lacks terminal punctuation, trim cleanly back to the previous sentence payoff!
    prev_term = -1
    for j in range(best_end - 1, max(best_start + 5, best_end - 11), -1):
        w_txt = str(words_all[j].get("word") or "").strip()
        if w_txt.endswith((".", "!")):
            prev_term = j
            break
    if prev_term != -1:
        tail_words = words_all[prev_term + 1 : best_end + 1]
        tail_last = str(words_all[best_end].get("word") or "").strip()
        if 1 <= len(tail_words) <= 9 and (tail_last.endswith("?") or not tail_last.endswith((".", "!"))):
            if (float(words_all[prev_term]["end"]) - start_t_ref) >= min_len:
                best_end = prev_term

    # Apply natural 0.08s lead-in and 0.35s breathing tail (without colliding into next sentence)
    snapped_start = max(0.0, float(words_all[best_start]["start"]) - 0.08)
    snapped_end = float(words_all[best_end]["end"]) + 0.35
    if best_end + 1 < n:
        next_w_start = float(words_all[best_end + 1]["start"])
        snapped_end = min(snapped_end, max(float(words_all[best_end]["end"]) + 0.12, next_w_start - 0.04))
    if (snapped_end - snapped_start) > max_len:
        snapped_end = snapped_start + max_len
    return round(snapped_start, 2), round(snapped_end, 2)


def _normalize_spoken_token(tok: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (tok or "").lower())


def _find_spoken_timestamp_in_clip(
    phrase: str,
    clip_words: list[dict[str, Any]],
    c_start: float,
) -> float | None:
    """
    Search `clip_words` (words actually spoken inside THIS clip) for a verbatim/numeric match
    to `phrase`. Returns clip-relative trigger timestamp (0.20s before spoken), or None if NOT spoken.
    """
    if not phrase or not clip_words:
        return None
    raw_tokens = re.findall(r"[A-Za-z0-9$%]+", phrase)
    sig_nums = [re.sub(r"[^0-9]", "", t) for t in raw_tokens if any(ch.isdigit() for ch in t)]
    sig_nums = [n for n in sig_nums if n]
    sig_words = [
        _normalize_spoken_token(t)
        for t in raw_tokens
        if not any(ch.isdigit() for ch in t) and len(_normalize_spoken_token(t)) >= 3 and _normalize_spoken_token(t) not in _CUE_STOPWORDS
    ]
    if not sig_nums and not sig_words:
        return None

    norm_clip = [_normalize_spoken_token(str(w.get("word") or "")) for w in clip_words]

    # 1) If the badge contains a number (e.g. '40', '35 Years', '$10M', '12th Round'), the number MUST appear spoken!
    if sig_nums:
        # Map common number words -> digits so 'forty' matches '40', 'twelve' matches '12', etc.
        _WORD_NUMS = {
            "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
            "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
            "twelve": "12", "twelfth": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
            "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
            "thirty": "30", "forty": "40", "fortieth": "40", "fifty": "50", "sixty": "60",
            "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
            "million": "1000000", "billion": "1000000000",
        }
        target_num = sig_nums[0]
        for idx, nw in enumerate(norm_clip):
            dig = re.sub(r"[^0-9]", "", nw) or _WORD_NUMS.get(nw, "")
            # Also handle compound spoken numbers like 'thirty' + 'five' -> '35'
            if not dig and idx + 1 < len(norm_clip):
                pass
            if dig == target_num or (len(target_num) >= 2 and target_num in dig):
                rel_t = max(0.3, round((float(clip_words[idx]["start"]) - c_start) - 0.20, 2))
                return rel_t
            # Compound tens + ones (e.g. 'thirty' + 'five' == '35')
            if nw in ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety") and idx + 1 < len(norm_clip):
                d1 = int(_WORD_NUMS[nw])
                d2_str = _WORD_NUMS.get(norm_clip[idx + 1], "")
                if d2_str.isdigit() and int(d2_str) < 10 and str(d1 + int(d2_str)) == target_num:
                    rel_t = max(0.3, round((float(clip_words[idx]["start"]) - c_start) - 0.20, 2))
                    return rel_t
        return None

    # 2) For name/entity/phrase badges (e.g. 'George Foreman', 'Louis Theroux', 'Amazon'):
    # Require at least one distinctive word (and if 2+ words like First Last, prefer matching the surname/both!)
    if len(sig_words) >= 2:
        # First try matching consecutive or nearby pair within 4 words
        for idx, nw in enumerate(norm_clip):
            if nw == sig_words[0] or (len(sig_words[0]) >= 5 and sig_words[0] in nw):
                window = norm_clip[max(0, idx - 2) : min(len(norm_clip), idx + 5)]
                if any(w2 == sig_words[1] or (len(sig_words[1]) >= 5 and sig_words[1] in w2) for w2 in window):
                    return max(0.3, round((float(clip_words[idx]["start"]) - c_start) - 0.20, 2))
        # Otherwise require the more specific (typically last/longest) name token to appear verbatim
        key_tok = max(sig_words, key=len)
        if len(key_tok) >= 5:
            for idx, nw in enumerate(norm_clip):
                if nw == key_tok or key_tok in nw:
                    return max(0.3, round((float(clip_words[idx]["start"]) - c_start) - 0.20, 2))
        return None

    key_tok = sig_words[0]
    if len(key_tok) < 4:
        return None
    for idx, nw in enumerate(norm_clip):
        if nw == key_tok or (len(key_tok) >= 5 and key_tok in nw):
            return max(0.3, round((float(clip_words[idx]["start"]) - c_start) - 0.20, 2))
    return None


def _ground_cues_to_clip_words(
    item: dict[str, Any],
    clip_words: list[dict[str, Any]],
    c_start: float,
    dur: float,
) -> None:
    """
    Strictly ground `popup_cues` and `stat_callouts` to words ACTUALLY spoken in this clip.
    - Drops any card whose name/number never appears in the clip transcript (e.g. pulled from episode description).
    - Re-anchors `at_sec` to 0.20s before the exact Whisper word timestamp (never 15–28s early!).
    """
    if not clip_words:
        return

    grounded_stats: list[dict[str, Any]] = []
    for sc in (item.get("stat_callouts") or []):
        st_text = str(sc.get("text") or "").strip()
        st_sub = str(sc.get("subtext") or "").strip()
        t_match = _find_spoken_timestamp_in_clip(st_text, clip_words, c_start)
        if t_match is None and st_sub:
            t_match = _find_spoken_timestamp_in_clip(f"{st_text} {st_sub}", clip_words, c_start)
        if t_match is not None and 0.3 <= t_match <= max(0.5, dur - 1.0):
            sc_copy = dict(sc)
            sc_copy["at_sec"] = t_match
            grounded_stats.append(sc_copy)
    item["stat_callouts"] = grounded_stats[:3]

    grounded_popups: list[dict[str, Any]] = []
    for pp in (item.get("popup_cues") or []):
        label = str(pp.get("label") or "").strip()
        t_match = _find_spoken_timestamp_in_clip(label, clip_words, c_start)
        if t_match is not None and 0.3 <= t_match <= max(0.5, dur - 1.0):
            pp_copy = dict(pp)
            pp_copy["at_sec"] = t_match
            grounded_popups.append(pp_copy)
    item["popup_cues"] = grounded_popups[:2]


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

    # Respect strict rules forbidding hashtags or extra hashtags
    if bool(rules.get("forbid_hashtags", False)) or bool(rules.get("strict_hashtags_only", False)):
        return []
    if any(p in low for p in ("no hashtags", "no hashtag", "no extra hashtags", "do not add hashtags", "do not use hashtags", "don't use hashtags", "only use these hashtags")):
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

    # Exclude any banned words or forbidden hashtags
    banned_low = {str(b).strip().lower().lstrip("#") for b in (rules.get("banned_words") or []) if str(b).strip()}
    forb_tags = {str(b).strip().lower().lstrip("#") for b in (rules.get("forbidden_hashtags") or []) if str(b).strip()}
    blocked_tags = banned_low | forb_tags
    return [t for t in found if t.lstrip("#").lower() not in blocked_tags][:4]


def enforce_strict_tags_and_mentions(
    title: str,
    description: str,
    rules: dict[str, Any] | None,
    *,
    platform: str = "youtube",
    audience_hashtags: list[str] | None = None,
) -> tuple[str, str]:
    """
    Deterministically enforce every campaign @mention and #hashtag rule on title & description:
      - forbid_hashtags=True -> strips ALL #hashtags from title and description
      - strict_hashtags_only=True -> strips any #hashtag not in required_hashtags
      - forbidden_hashtags -> strips those exact #hashtags
      - forbid_mentions=True -> strips ALL @mentions from title and description
      - strict_mentions_only=True -> strips any @mention not in allowed platform mentions
      - forbidden_mentions -> strips those exact @mentions
      - Platform-specific @mentions -> guarantees ONLY the target platform's @mentions are present
    """
    r = rules or {}
    forbid_hashtags = bool(r.get("forbid_hashtags", False))
    strict_hashtags_only = bool(r.get("strict_hashtags_only", False))
    forbid_mentions = bool(r.get("forbid_mentions", False))
    strict_mentions_only = bool(r.get("strict_mentions_only", False))

    req_hashtags = [str(x).strip() for x in (r.get("required_hashtags") or []) if str(x).strip()]
    forb_hashtags = {str(x).strip().lower().lstrip("#") for x in (r.get("forbidden_hashtags") or []) if str(x).strip()}
    forb_mentions = {str(x).strip().lower().lstrip("@") for x in (r.get("forbidden_mentions") or []) if str(x).strip()}

    mbp = r.get("required_mentions_by_platform") if isinstance(r.get("required_mentions_by_platform"), dict) else {}
    plat_key = (platform or "youtube").strip().lower()
    plat_mentions = [str(m).strip() for m in (mbp.get(plat_key) or []) if str(m).strip()]
    raw_mentions = [str(m).strip() for m in (r.get("required_mentions") or []) if str(m).strip()]
    target_mentions = [] if forbid_mentions else (plat_mentions if plat_mentions else raw_mentions)

    other_plat_mentions = {
        str(m).strip().lower().lstrip("@")
        for pk, ml in mbp.items()
        if str(pk).lower() != plat_key
        for m in (ml or [])
        if str(m).strip()
    } - {m.lower().lstrip("@") for m in target_mentions}

    t = (title or "").strip()
    d = (description or "").strip()

    # 1. Enforce #hashtag restrictions on BOTH title and description
    allowed_tags_low = {x.lower().lstrip("#") for x in req_hashtags}
    if not strict_hashtags_only and audience_hashtags:
        allowed_tags_low |= {x.lower().lstrip("#") for x in audience_hashtags}

    def _clean_hashtags(text: str) -> str:
        if forbid_hashtags:
            return re.sub(r"(?<!\w)#[A-Za-z0-9_]+", "", text)
        def _repl(m: re.Match[str]) -> str:
            tok = m.group(0)[1:].lower()
            if tok in forb_hashtags:
                return ""
            if strict_hashtags_only and tok not in allowed_tags_low:
                return ""
            return m.group(0)
        return re.sub(r"(?<!\w)#[A-Za-z0-9_]+", _repl, text)

    t = _clean_hashtags(t)
    d = _clean_hashtags(d)

    # 2. Enforce @mention restrictions on BOTH title and description
    allowed_mentions_low = {x.lower().lstrip("@") for x in target_mentions}

    def _clean_mentions(text: str) -> str:
        if forbid_mentions:
            return re.sub(r"(?<!\w)@[A-Za-z0-9_.-]+", "", text)
        def _repl(m: re.Match[str]) -> str:
            tok = m.group(0)[1:].lower().rstrip(".,;:!?")
            if tok in forb_mentions or tok in other_plat_mentions:
                return ""
            if strict_mentions_only and tok not in allowed_mentions_low:
                return ""
            return m.group(0)
        return re.sub(r"(?<!\w)@[A-Za-z0-9_.-]+", _repl, text)

    t = _clean_mentions(t)
    d = _clean_mentions(d)

    # Clean collapsed spaces while preserving newlines
    t = re.sub(r"[ \t]{2,}", " ", t).strip()
    d = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in d.splitlines()).strip()

    # 3. Guarantee required @mentions (if allowed)
    if not forbid_mentions:
        for mention in target_mentions:
            m = mention.strip()
            if not m:
                continue
            if not m.startswith("@") and " " not in m and "http" not in m.lower():
                m = f"@{m}"
            if m.lower().lstrip("@") in forb_mentions:
                continue
            if m.lower() not in d.lower():
                d = f"{d} {m}".strip()

    # 4. Guarantee required #hashtags (and audience hashtags unless strict/forbidden)
    if not forbid_hashtags:
        tags_to_add = list(req_hashtags)
        if not strict_hashtags_only and audience_hashtags:
            tags_to_add.extend(audience_hashtags)
        for tag in tags_to_add:
            t_raw = str(tag or "").strip()
            if not t_raw or t_raw.lower().lstrip("#") in forb_hashtags:
                continue
            t_fmt = t_raw if (t_raw.startswith("#") or " " in t_raw) else f"#{t_raw}"
            if t_raw.lower() not in d.lower() and t_fmt.lower() not in d.lower():
                d = f"{d} {t_fmt}".strip()

    return t, d


def plan_viral_clips(
    transcript_path: str | Path,
    campaign_rules: dict[str, Any] | None = None,
    max_clips: int = 6,
    on_progress: Callable[[float, str], None] | None = None,
    video_title: str = "",
    avoid_ranges: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Run chunked Gemini viral clip + zoom/SFX planning over a word-level transcript JSON."""
    data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    segments = data.get("segments", [])
    rules = campaign_rules or {}

    if not segments:
        return []

    is_manual_mode = bool(rules.get("is_manual_mode", False))
    channel_preset_key = str(rules.get("channel_preset") or "").strip().lower()
    channel_preset = get_channel_preset(channel_preset_key)

    # Channel-agnostic 3-axis Quick Clip / Growth Mode selectors (requested vs resolved)
    requested_preset = str(rules.get("requested_preset") or "auto").strip().lower()
    requested_mood = str(rules.get("requested_mood") or "auto").strip().lower()
    requested_mode = str(rules.get("requested_mode") or "auto").strip().lower()
    resolved_preset_key = str(rules.get("resolved_preset") or "").strip().lower()
    resolved_mood_default = str(rules.get("resolved_mood") or "").strip().lower()
    resolved_mode_default = str(rules.get("resolved_mode") or "").strip().lower()
    preset_profile = resolve_preset_profile(resolved_preset_key or requested_preset or channel_preset_key)
    if is_manual_mode and not preset_profile:
        preset_profile = CONTENT_PRESETS["podcast"]
    resolved_preset_key = preset_profile["key"] if preset_profile else ""
    if is_manual_mode:
        if resolved_mood_default not in MOOD_PROFILES:
            resolved_mood_default = preset_profile["default_mood"] if preset_profile else "dark"
        if resolved_mode_default not in MODE_PROFILES:
            resolved_mode_default = preset_profile["default_mode"] if preset_profile else "viral"

    manual_start = rules.get("manual_start_sec")
    manual_end = rules.get("manual_end_sec")
    if manual_start is not None or manual_end is not None:
        ms = float(manual_start or 0.0)
        me = float(manual_end) if manual_end is not None else float(segments[-1]["end"])
        filtered_segs = [s for s in segments if float(s["end"]) >= ms and float(s["start"]) <= me]
        if filtered_segs:
            segments = filtered_segs

    if not settings.gemini_api_key:
        return _heuristic_fallback_plan(segments, rules, max_clips)

    min_len = max(10, int(rules.get("min_clip_seconds", 25 if is_manual_mode else 18) or 18))
    max_len = min(59, int(rules.get("max_clip_seconds", 55) or 55))
    music_mode = str(rules.get("music_mode") or "auto").strip().lower()
    cutting_intensity = str(rules.get("cutting_intensity") or "smart_auto").strip().lower()
    manual_focus = str(rules.get("focus_prompt") or "").strip()
    require_bg_music = bool(rules.get("require_bg_music", is_manual_mode)) and (music_mode != "none") and (requested_mood != "raw")
    caption_preset = str(rules.get("caption_preset") or (channel_preset["caption_preset"] if channel_preset else "")).strip().lower()
    min_viral_score_10 = float(rules.get("min_viral_score_10") or (7.0 if is_manual_mode else 0.0))
    required_title_text = str(rules.get("required_title_text") or "").strip()
    allowed_low = {str(p).strip().lower() for p in (rules.get("allowed_platforms") or []) if str(p).strip()}
    if "tiktok" in allowed_low and "youtube" not in allowed_low:
        primary_platform = "tiktok"
    elif rules.get("allows_youtube_shorts") is False and ("tiktok" in allowed_low or not allowed_low):
        primary_platform = "tiktok"
    else:
        primary_platform = "youtube"

    forbid_hashtags = bool(rules.get("forbid_hashtags", False))
    strict_hashtags_only = bool(rules.get("strict_hashtags_only", False))
    forbid_mentions = bool(rules.get("forbid_mentions", False))
    strict_mentions_only = bool(rules.get("strict_mentions_only", False))
    forbidden_hashtags = rules.get("forbidden_hashtags") or []
    forbidden_mentions = rules.get("forbidden_mentions") or []
    required_hashtags = [] if forbid_hashtags else (rules.get("required_hashtags") or [])
    mentions_by_plat = rules.get("required_mentions_by_platform") if isinstance(rules.get("required_mentions_by_platform"), dict) else {}
    primary_mentions = [str(m).strip() for m in (mentions_by_plat.get(primary_platform) or []) if str(m).strip()]
    raw_mentions = [str(m).strip() for m in (rules.get("required_mentions") or []) if str(m).strip()]
    # Use ONLY the campaign's primary platform mentions (upload_worker auto-swaps on cross-posts!)
    required_mentions = [] if forbid_mentions else (primary_mentions if primary_mentions else raw_mentions)
    required_desc_text = sanitize_required_description_text(str(rules.get("required_description_text") or ""))
    campaign_summary = str(rules.get("campaign_summary") or "").strip()
    raw_rules_excerpt = str(rules.get("raw_rules_excerpt") or "").strip()
    doc_visual_notes = str(rules.get("doc_visual_notes") or "").strip()
    no_clickbait = bool(rules.get("no_clickbait", False))
    forbid_blurred_bg = bool(rules.get("forbid_blurred_bg", False))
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
        f"- MANDATORY BACKGROUND MUSIC: Set music_mood='{music_mode}' for every clip."
        if (music_mode not in ("auto", "none", "") and perms["allow_background_music"])
        else (
            "- ESSENTIAL VIDEO-MATCHED BACKGROUND MUSIC (NEVER return 'none'): Choose the exact music_mood that matches THIS clip's energy and emotion: "
            "'emotional' (heartfelt, personal story, sad/inspiring advice), "
            "'cinematic_story' (documentary, deep storytelling, history, investigative reveal), "
            "'tension' (dramatic, urgent, controversial, high-stakes debate), "
            "'hype' (high-energy wins, motivation, sports, breakthroughs, gaming), "
            "'comedy_quirky' (funny banter, roast, prank, lighthearted moments), "
            "'podcast_ambient' (clean smart business/podcast conversation). Every clip MUST have a fitting non-'none' music_mood."
            if (require_bg_music and perms["allow_background_music"])
            else (
                "- Pick music_mood that matches the exact emotional tone of THIS clip ('emotional', 'cinematic_story', 'tension', 'hype', 'podcast_ambient', 'comedy_quirky', or 'none' if raw audio/laughter lands better)."
                if perms["allow_background_music"]
                else "- Campaign rules forbid background music: set music_mood='none' for every clip."
            )
        )
    )

    spk_ctx = extract_speaker_context(video_title=video_title, channel_name=str(rules.get("creator_name") or ""))
    for chunk_idx, chunk in enumerate(chunks):
        if on_progress:
            pct = (chunk_idx / max(1, len(chunks))) * 95.0
            on_progress(pct, f"Gemini analyzing chunk {chunk_idx + 1} / {len(chunks)}...")
        chunk_text = _format_chunk_for_prompt(chunk)
        if is_manual_mode:
            clips_per_chunk = max(1, min(4, max_clips))
            preset_block = (
                f"{preset_profile['hook_prompt']}\n"
                if preset_profile
                else (f"{channel_preset['ai_niche_prompt']}\n" if channel_preset else "")
            )
            mood_directive = (
                f"- PER-CLIP MOOD (AUTO): Choose the best `resolved_mood` for EACH individual clip ('dark', 'hype', 'clean', 'curious', or 'raw') — e.g. emotional confession -> 'dark', fast rant -> 'hype', calm tip -> 'clean', tech/science fact -> 'curious', raw comedy -> 'raw'. (Video default: '{resolved_mood_default}').\n"
                if requested_mood == "auto"
                else f"- LOCKED MOOD: Set `resolved_mood='{resolved_mood_default}'` on every clip.\n"
            )
            mode_directive = (
                f"- PER-CLIP MODE (AUTO): Choose the best `resolved_mode` for EACH individual clip ('viral', 'clean_pro', 'story', or 'raw') — e.g. emotional story -> 'story', fast rant/tip -> 'viral', 2-speaker podcast -> 'clean_pro', authentic raw moment -> 'raw'. (Video default: '{resolved_mode_default}').\n"
                if requested_mode == "auto"
                else f"- LOCKED MODE: Set `resolved_mode='{resolved_mode_default}'` on every clip.\n"
            )
            prompt = (
                "You are an elite viral YouTube Shorts & TikTok producer in QUICK CLIP / GROWTH MODE (channel-agnostic, zero Content Rewards rules).\n"
                f"Analyze transcript chunk {chunk_idx + 1}/{len(chunks)} and:\n"
                "1) Detect the video's content_style ('podcast', 'funny_comedy', 'livestream_gaming', 'interview_news', or 'motivational_speech').\n"
                f"2) Select up to {clips_per_chunk} highest-retention standalone clips ({min_len}–{max_len}s sweet spot).\n\n"
                f"{preset_block}\n"
                f"- RESOLVED PRESET: Set `resolved_preset='{resolved_preset_key or 'podcast'}'` on every clip.\n"
                f"{mood_directive}"
                f"{mode_directive}\n"
                "STRICT QUALITY & STORY-ARC RULES:\n"
                f"- DURATION: Strictly {min_len} to {max_len} seconds (25–55s sweet spot; never > 58s).\n"
                "- COMPLETE MINI-STORY ARC: Every clip MUST have (a) 0–3s Instant Hook -> (b) Value/Tension -> (c) Clean Payoff or Looping End.\n"
                "- NEVER cut mid-sentence (never end on 'are like', 'and', 'but', 'because', or a trailing question with no answer).\n"
                "- NEVER start with 'Hey guys', 'Welcome back', 'So yeah', 'Um', or ambiguous cold-open pronouns ('They\\'ve always been there', 'And it...', 'It was...') with no clear subject.\n"
                "- CAP HOST/INTERVIEWER QUESTIONS TO <= 6 SECONDS MAX: Never spend 15–22 seconds on the host asking a setup question! Prefer starting directly on the guest's answer (or at most a tight 3–6s question right before the guest speaks).\n"
                "- AVOID DATED PROMO READS: Skip sponsor plugs, Netflix/event broadcast date promos, or future-tense hype for events that have already passed.\n"
                "- STRICT QUALITY SCORE (`viral_score_10` from 1.0 to 10.0, and `viral_score = viral_score_10 * 10`): Be honest and harsh — clips scoring below 7.0 are AUTO-SKIPPED! Return empty clips list if this chunk has no 7+/10 moments.\n"
                + (f"- USER FOCUS INSTRUCTION (HIGHEST PRIORITY): {manual_focus}\n" if manual_focus else "")
                + (
                    f"- TIME WINDOW: Stay strictly inside {float(manual_start or 0.0):.1f}s to {float(manual_end or 0.0):.1f}s.\n"
                    if (manual_start is not None and manual_end is not None)
                    else ""
                )
                + (
                    "- ALREADY CLIPPED RANGES (DO NOT RE-CLIP OR OVERLAP): "
                    + ", ".join(f"{s:.1f}s-{e:.1f}s" for s, e in (avoid_ranges or [])[:20])
                    + "\n"
                    if avoid_ranges
                    else ""
                )
                + "- MULTI-SEGMENT STITCHING (OPTIONAL): If a great story has a boring 8–15s tangent in the middle, you MAY return 2 tight `sub_segments` (e.g. setup + punchline, combined duration within limits) and we will stitch them seamlessly with a 150ms crossfade/whoosh! Otherwise leave `sub_segments` empty.\n"
                + "- REQUIRED PER-CLIP OUTPUT FIELDS:\n"
                "  * `hook_banner_text`: Punchy 3–6 word title shown at top for the first 3s (e.g. 'How He Made $10M', 'Why 99% Stay Broke').\n"
                "  * `emphasis_words`: 4–10 exact spoken power words or numbers from THIS clip to highlight larger & bolder in subtitles.\n"
                "  * `stat_callouts`: Optional 1–3 crisp stat badges (e.g. text='$10M', '99%', '3 Steps' + exact relative `at_sec`) ONLY for numbers/stats ACTUALLY spoken verbatim inside THIS clip's transcript (NEVER pull names/stats from the episode title/description!).\n"
                "  * `popup_cues`: Optional 1–2 entity/brand badges ONLY when the speaker explicitly says that name/brand inside THIS clip's transcript, with `at_sec` set to the exact second they say it.\n"
                "  * `depth_beats`: Optional 1–2 massive 'Text Behind Speaker' beats (2.2–3.2s each): Beat 1 opening hook at `at_sec=0.2` (2–3 ultra-short punchy words like '99% FAIL', '$10M SECRET', 'STOP WAITING', color_style='white'); Beat 2 mid-clip climax/stat (1–2 words or big number like 'DISCIPLINE', '$500K', 'NO EXCUSES', color_style='accent').\n"
                "  * `zoom_beats`: 3–6 relative timestamps (seconds from clip start, roughly every 5–7s on key punchlines/emphasis) for smooth punch-in zooms & SFX.\n"
                "  * `broll_cues`: Only for `viral` mode (`curiosity`/`value`), 1–2 concrete visual nouns actually spoken in the clip (leave EMPTY for `story`, `clean_pro`, and `raw` modes!).\n"
                + _human_metadata_rules_block(resolved_preset_key or "podcast", speaker_context=spk_ctx)
                + f"{music_instruction}\n\n"
                + (f"SOURCE VIDEO / SPEAKERS: {spk_ctx}\n\n" if spk_ctx else "")
                + f"TRANSCRIPT:\n{chunk_text}"
            )
        else:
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
                f"- Clip duration MUST be between {min_len} and {max_len} seconds (strictly under 60s; target the 30-45s retention sweet spot when possible).\n"
                "- SCORING RUBRIC FOR `viral_score` (0-100): Hook strength in first 2s (0-40) + Complete emotional/insightful payoff (0-35) + Alignment with THIS campaign's exact topic/creator/brief goals (0-25).\n"
                "- VIRAL RETENTION PLAYBOOK (Hormozi / OpusClip / Ali Abdaal standard):\n"
                "  * IN-MEDIAS-RES HOOK: NEVER start with conversational warmups ('So yeah...', 'Um...', 'Great question', 'Welcome back'). Cut straight to the boldest claim, stark contrast ('Most people do X, top 1% do Y'), dollar figure, or emotional turn!\n"
                "  * SELF-CONTAINED MICRO-STORY: Every clip MUST deliver a complete setup -> tension -> punchline/payoff (bonus points if the ending loops seamlessly back to the opening hook).\n"
                "  * SCROLL-STOPPING `hook_text` (4 to 9 punchy words): Write a sharp curiosity-gap overlay headline (e.g. 'The $10M mistake most founders make') that grounds viewers scrolling on mute.\n"
                "  * ATTENTION RESETS: Place subtle zoom cues on major emotional shifts or key takeaways so no talking-head stretch feels static for >10s.\n"
                f"- Required Title text/name (MUST appear in title): {required_title_text or 'Follow campaign rules below'}\n"
                + ("- NO CLICKBAIT RULE (STRICT): Title and hook_text MUST be 100% truthful to the exact words spoken in the clip. NEVER exaggerate, twist the speaker's words, or use misleading clickbait!\n" if no_clickbait else "")
                + ("- HASHTAGS STRICTLY FORBIDDEN: Do NOT include ANY #hashtags anywhere in title or description!\n" if forbid_hashtags else f"- Required hashtags (MUST appear in description): {required_hashtags}\n")
                + ("- STRICT HASHTAGS ONLY: Do NOT add any hashtags beyond required_hashtags!\n" if strict_hashtags_only and not forbid_hashtags else f"- Top-tier / target audience hashtags (MUST also include in description for geo targeting): {audience_hashtags}\n")
                + (f"- Forbidden #hashtags (NEVER use): {forbidden_hashtags}\n" if forbidden_hashtags else "")
                + ("- @MENTIONS STRICTLY FORBIDDEN: Do NOT tag or @mention ANY account in title or description!\n" if forbid_mentions else f"- Required {primary_platform.title()} @mentions ONLY (do NOT dump other platforms' handles here): {required_mentions}\n")
                + (f"- Forbidden @mentions (NEVER tag): {forbidden_mentions}\n" if forbidden_mentions else "")
                + f"- Required literal video description text (ONLY if specified — NEVER paste channel bio rules into the video description): {required_desc_text or 'None'}\n"
                f"- Banned words/topics to strictly avoid in title, description, and clip selection: {banned_words}\n"
                f"- Campaign editing & formatting guidelines: {guidelines}\n"
                + (f"- VISUAL STYLE FROM BRIEF REFERENCE IMAGES (match this look!): {doc_visual_notes}\n" if doc_visual_notes else "")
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
                f"{_human_metadata_rules_block('podcast', speaker_context=spk_ctx)}"
                f"{music_instruction}\n\n"
                + (f"SOURCE VIDEO / SPEAKERS: {spk_ctx}\n\n" if spk_ctx else "")
                + f"TRANSCRIPT:\n{chunk_text}"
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
            # Validate optional 2-segment stitching (`sub_segments`: skip a boring 8-15s middle tangent!)
            raw_subs = list(clip.sub_segments or [])
            valid_subs: list[dict[str, float]] = []
            if len(raw_subs) == 2:
                s0, e0 = float(raw_subs[0].start_sec), float(raw_subs[0].end_sec)
                s1, e1 = float(raw_subs[1].start_sec), float(raw_subs[1].end_sec)
                gap_mid = s1 - e0
                if (e0 - s0) >= 6.0 and (e1 - s1) >= 6.0 and 3.0 <= gap_mid <= 45.0:
                    # Snap each sub-segment cleanly to word boundaries
                    if words_all:
                        w0 = [w for w in words_all if float(w["end"]) > s0 and float(w["start"]) < e0]
                        w1 = [w for w in words_all if float(w["end"]) > s1 and float(w["start"]) < e1]
                        if w0 and w1:
                            s0 = max(0.0, float(w0[0]["start"]) - 0.10)
                            e0 = float(w0[-1]["end"]) + 0.18
                            s1 = max(e0 + 1.0, float(w1[0]["start"]) - 0.10)
                            e1 = float(w1[-1]["end"]) + 0.35
                    comb_dur = (e0 - s0) + (e1 - s1)
                    if min_len <= comb_dur <= 59.4:
                        valid_subs = [
                            {"start_sec": round(s0, 2), "end_sec": round(e0, 2)},
                            {"start_sec": round(s1, 2), "end_sec": round(e1, 2)},
                        ]
                        c_start, c_end = s0, e1

            # Snap start/end strictly to complete sentence boundaries (no mid-sentence starts or cut-off endings!)
            if not valid_subs and words_all:
                c_start, c_end = _snap_clip_to_sentence_boundaries(
                    words_all,
                    c_start,
                    c_end,
                    min_len=min_len,
                    max_len=min(58.8, max(max_len + 4.0, 58.6)),
                )
            if valid_subs:
                dur = round(sum(seg["end_sec"] - seg["start_sec"] for seg in valid_subs), 2)
            else:
                dur = round(c_end - c_start, 2)
                if dur > 59.4:
                    c_end = c_start + 59.2
                    dur = 59.2
            if dur < min_len or dur > 59.5:
                continue
            item = clip.model_dump()
            item["sub_segments"] = valid_subs
            item["stat_callouts"] = [
                {
                    "at_sec": round(float(sc.get("at_sec", 0.0)), 2),
                    "text": str(sc.get("text") or "").strip()[:16],
                    "subtext": str(sc.get("subtext") or "").strip()[:24],
                    "duration_sec": float(sc.get("duration_sec", 2.0)),
                }
                for sc in (item.get("stat_callouts") or [])
                if str(sc.get("text") or "").strip() and 0.3 <= float(sc.get("at_sec", 0.0)) <= (dur - 0.8)
            ][:3]
            # Ground ALL pop-up cards & stat callouts strictly to words spoken in THIS clip (never episode desc!)
            if words_all:
                if valid_subs:
                    cw_for_ground = [
                        w for w in words_all
                        if any(float(w["end"]) > seg["start_sec"] and float(w["start"]) < seg["end_sec"] for seg in valid_subs)
                    ]
                else:
                    cw_for_ground = [w for w in words_all if float(w["end"]) > c_start and float(w["start"]) < c_end]
                _ground_cues_to_clip_words(item, cw_for_ground, c_start, dur)
            # Normalize viral_score_10 (1..10) & viral_score (0..100) and auto-skip low-scoring clips (< 7.0) in Growth Mode
            raw_v10 = float(item.get("viral_score_10") or 0.0)
            raw_v100 = float(item.get("viral_score") or 0.0)
            if raw_v10 <= 0.0 and raw_v100 > 0.0:
                raw_v10 = round(raw_v100 / 10.0, 1)
            elif raw_v10 > 0.0 and (raw_v100 <= 10.0 or is_manual_mode):
                raw_v100 = round(min(100.0, raw_v10 * 10.0), 1)
            item["viral_score_10"] = round(max(1.0, min(10.0, raw_v10 or 7.5)), 1)
            item["viral_score"] = round(max(0.0, min(100.0, raw_v100)), 1)
            if min_viral_score_10 > 0.0 and item["viral_score_10"] < min_viral_score_10:
                continue

            # Populate hook_banner_text & canonical Growth Mode metadata aliases
            hb = str(item.get("hook_banner_text") or "").strip()
            if not hb:
                hb_words = str(item.get("hook_text") or item.get("title") or "").split()[:6]
                hb = " ".join(hb_words).strip(".,!?;:\"' ")
            item["hook_banner_text"] = hb
            item["yt_title"] = str(item.get("title") or "")
            item["yt_description"] = str(item.get("description") or "")
            item["hashtags"] = [
                (t if str(t).startswith("#") else f"#{t}")
                for t in (item.get("tags") or [])
                if str(t).strip()
            ]
            item["emphasis_words"] = [str(w).strip() for w in (item.get("emphasis_words") or []) if str(w).strip()][:12]
            item["broll_queries"] = list(item.get("broll_cues") or [])

            # Merge Gemini's zoom_beats into zoom_cues (smooth 1.0x -> 1.12x punch-in zooms!)
            beats = [round(float(b), 2) for b in (item.get("zoom_beats") or []) if 0.8 <= float(b) <= (dur - 1.5)]
            item["zoom_beats"] = sorted(set(beats))
            existing_z = list(item.get("zoom_cues") or [])
            for bt in item["zoom_beats"]:
                if not any(abs(float(z.get("at_sec", -99.0)) - bt) < 2.2 for z in existing_z):
                    existing_z.append({"at_sec": bt, "scale": 1.12, "duration_sec": 2.2, "style": "punch_in"})
            item["zoom_cues"] = sorted(existing_z, key=lambda x: float(x.get("at_sec", 0.0)))

            item["start_sec"] = round(c_start, 2)
            item["end_sec"] = round(c_end, 2)
            item["duration_sec"] = dur
            item["content_style"] = detected_style
            item["style_profile"] = style_profile

            # Resolve final per-clip Preset / Mood / Mode (locking non-'auto' choices, allowing per-clip AI when 'auto')
            if is_manual_mode:
                clip_preset = (
                    resolved_preset_key
                    if resolved_preset_key in CONTENT_PRESETS
                    else (
                        str(item.get("resolved_preset") or "podcast").strip().lower()
                        if str(item.get("resolved_preset") or "").strip().lower() in CONTENT_PRESETS
                        else "podcast"
                    )
                )
                ai_mood = str(item.get("resolved_mood") or "").strip().lower()
                clip_mood = (
                    ai_mood
                    if (requested_mood == "auto" and ai_mood in MOOD_PROFILES)
                    else (resolved_mood_default if resolved_mood_default in MOOD_PROFILES else CONTENT_PRESETS[clip_preset]["default_mood"])
                )
                ai_mode = str(item.get("resolved_mode") or "").strip().lower()
                clip_mode = (
                    ai_mode
                    if (requested_mode == "auto" and ai_mode in MODE_PROFILES)
                    else (resolved_mode_default if resolved_mode_default in MODE_PROFILES else CONTENT_PRESETS[clip_preset]["default_mode"])
                )
                item["requested_preset"] = requested_preset
                item["requested_mood"] = requested_mood
                item["requested_mode"] = requested_mode
                item["resolved_preset"] = clip_preset
                item["resolved_mood"] = clip_mood
                item["resolved_mode"] = clip_mode
                item["accent_color"] = CONTENT_PRESETS[clip_preset]["accent_color"]
                mood_prof = MOOD_PROFILES[clip_mood]
                item["music_mood"] = mood_prof["fallback_music_mood"] if mood_prof["allow_music"] else "none"
                mode_prof_cur = MODE_PROFILES[clip_mode]
                user_depth_req = rules.get("enable_depth_layer")
                depth_on = (
                    False
                    if (user_depth_req is False or clip_mode == "raw")
                    else bool(mode_prof_cur.get("enable_depth_layer", True))
                )
                item["enable_depth_layer"] = depth_on
                if not depth_on:
                    item["depth_beats"] = []
                else:
                    max_db = int(mode_prof_cur.get("depth_max_beats", 2))
                    raw_db = list(item.get("depth_beats") or [])
                    if clip_mode == "clean_pro":
                        raw_db = [b for b in raw_db if float(b.get("at_sec", 99.0)) <= 1.2]
                    item["depth_beats"] = raw_db[:max_db]
            elif channel_preset:
                item["channel_preset"] = channel_preset["key"]
                item["accent_color"] = channel_preset["accent_color"]
            if sample_style:
                item["sample_style"] = sample_style
            item["editing_permissions"] = perms
            item["no_clickbait"] = no_clickbait
            item["forbid_blurred_bg"] = forbid_blurred_bg
            if doc_visual_notes:
                item["doc_visual_notes"] = doc_visual_notes
            if mentions_by_plat:
                item["required_mentions_by_platform"] = mentions_by_plat
            if not perms["allow_zoom_sfx"]:
                item["zoom_cues"] = []
                item["sfx_cues"] = []
            else:
                # In Channel Growth Mode allow smooth 1.12x punch-ins; in CR Mode keep style_profile cap
                max_z = 1.12 if is_manual_mode else float(style_profile["max_zoom"])
                for zc in item.get("zoom_cues") or []:
                    zc["scale"] = min(max_z, float(zc.get("scale", 1.10 if is_manual_mode else 1.07)))
                max_sfx = 4 if is_manual_mode else int(style_profile["max_sfx"])
                sfx_db = -15.5 if is_manual_mode else float(style_profile["sfx_db"])
                min_sfx_gap = 6.0 if is_manual_mode else 10.0
                filtered_sfx: list[dict[str, Any]] = []
                for s in sorted(item.get("sfx_cues") or [], key=lambda x: float(x.get("at_sec", 0.0))):
                    st = float(s.get("at_sec", 0.0))
                    if not filtered_sfx or (st - float(filtered_sfx[-1]["at_sec"])) >= min_sfx_gap:
                        s["volume_db"] = min(sfx_db, float(s.get("volume_db", sfx_db)))
                        filtered_sfx.append(s)
                    if len(filtered_sfx) >= max_sfx:
                        break
                item["sfx_cues"] = filtered_sfx
            if not perms["allow_background_music"] or music_mode == "none" or item.get("resolved_mood") == "raw":
                item["music_mood"] = "none"
            elif is_manual_mode and item.get("resolved_mood") in MOOD_PROFILES:
                mp = MOOD_PROFILES[item["resolved_mood"]]
                item["music_mood"] = mp["fallback_music_mood"] if mp["allow_music"] else "none"
            elif music_mode not in ("auto", ""):
                item["music_mood"] = music_mode
            elif require_bg_music and str(item.get("music_mood") or "none").lower() == "none":
                if channel_preset:
                    item["music_mood"] = channel_preset["default_music_mood"]
                else:
                    style_music_fallback = {
                        "funny_comedy": "comedy_quirky",
                        "livestream_gaming": "hype",
                        "motivational_speech": "emotional",
                        "interview_news": "cinematic_story",
                        "podcast": "podcast_ambient",
                    }
                    item["music_mood"] = style_music_fallback.get(detected_style, "podcast_ambient")

            item["is_manual_mode"] = is_manual_mode
            item["require_bg_music"] = require_bg_music and (item.get("resolved_mood") != "raw")
            item["cutting_intensity"] = cutting_intensity
            if caption_preset or channel_preset or item.get("resolved_preset"):
                st_copy = dict(item.get("sample_style") or {})
                if caption_preset:
                    st_copy["caption_style"] = caption_preset
                elif item.get("resolved_mode") in MODE_PROFILES:
                    st_copy["caption_style"] = MODE_PROFILES[item["resolved_mode"]]["caption_preset"]
                if item.get("accent_color"):
                    st_copy["caption_color_hex"] = item["accent_color"]
                elif channel_preset:
                    st_copy["caption_color_hex"] = channel_preset["accent_color"]
                item["sample_style"] = st_copy
            if not perms["allow_broll_overlays"]:
                item["broll_cues"] = []
                item["popup_cues"] = []
            else:
                if not style_profile["allow_fullscreen_broll"]:
                    item["broll_cues"] = []
                if not style_profile["allow_popups"]:
                    item["popup_cues"] = []
            # Hard-enforce human US-style metadata (strip spam hashtags & ALL-CAPS) + CR tag/mention rules
            title = str(item.get("title") or "").strip()
            desc = str(item.get("description") or "").strip()
            title, desc = _sanitize_human_metadata(title, desc, required_hashtags=required_hashtags)
            if required_title_text and required_title_text.lower() not in title.lower():
                candidate_title = f"{title} | {required_title_text}"
                title = candidate_title[:95] if len(candidate_title) <= 95 else f"{required_title_text}: {title}"[:95]

            if required_desc_text and required_desc_text.lower() not in desc.lower():
                desc = f"{desc}\n{required_desc_text}".strip()

            title, desc = enforce_strict_tags_and_mentions(
                title,
                desc,
                rules,
                platform=primary_platform,
                audience_hashtags=[] if is_manual_mode else audience_hashtags,
            )
            title, desc = _sanitize_human_metadata(title, desc, required_hashtags=required_hashtags)
            item["title"] = title
            item["description"] = desc

            # Mirror allowed hashtags into YouTube tags list (respecting forbidden hashtags)
            forb_t_low = {str(x).strip().lower().lstrip("#") for x in forbidden_hashtags if str(x).strip()}
            tags_list = [
                str(x).strip().lstrip("#")
                for x in (item.get("tags") or [])
                if str(x).strip() and str(x).strip().lower().lstrip("#") not in forb_t_low
            ]
            if not forbid_hashtags:
                for tag in [*required_hashtags, *audience_hashtags]:
                    clean_t = str(tag or "").strip().lstrip("#")
                    if clean_t and clean_t.lower() not in forb_t_low and clean_t.lower() not in {x.lower() for x in tags_list}:
                        tags_list.append(clean_t)
            item["tags"] = tags_list[:15]
            all_candidates.append(item)

    deduped = _deduplicate_clips(all_candidates)[:max_clips]

    # Lightweight Gemini Subtitle Proofreader pass on each final selected clip (exact timestamp alignment!)
    words_all = data.get("words") or []
    if words_all and settings.gemini_api_key:
        for idx_c, c_item in enumerate(deduped):
            if on_progress:
                on_progress(95.0 + (idx_c / max(1, len(deduped))) * 4.0, f"Proofreading subtitles for clip {idx_c + 1}/{len(deduped)}...")
            subs = c_item.get("sub_segments") or []
            if len(subs) == 2:
                raw_cw = [
                    w for w in words_all
                    if any(float(w["end"]) > seg["start_sec"] and float(w["start"]) < seg["end_sec"] for seg in subs)
                ]
            else:
                cs, ce = float(c_item["start_sec"]), float(c_item["end_sec"])
                raw_cw = [w for w in words_all if float(w["end"]) > cs and float(w["start"]) < ce]
            if raw_cw:
                pr_words = proofread_clip_words(raw_cw, video_title=video_title)
                c_item["proofread_words"] = pr_words
                # Re-ground stat_callouts & popup_cues against proofread words (e.g. '14' -> '40'!)
                _ground_cues_to_clip_words(
                    c_item,
                    pr_words,
                    float(c_item["start_sec"]),
                    float(c_item.get("duration_sec") or 30.0),
                )

    return deduped
