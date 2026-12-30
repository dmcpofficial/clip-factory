from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# 1. GENERIC CONTENT PRESETS (Channel-Agnostic Visual & Hook Identity)
# ---------------------------------------------------------------------------
CONTENT_PRESETS: dict[str, dict[str, Any]] = {
    "podcast": {
        "key": "podcast",
        "label": "Podcast / Conversation",
        "short_label": "Podcast",
        "accent_color": "#FFE600",  # Bright Yellow
        "default_mood": "dark",
        "default_mode": "clean_pro",
        "prioritize_split_screen": True,
        "emphasize_numbers": False,
        "punchy_emphasis": False,
        "prioritize_broll": False,
        "description": "Storytelling & debate hooks, yellow #FFE600 accent, prioritizes 2-speaker split-screen.",
        "hook_prompt": (
            "PRESET: PODCAST / CONVERSATION\n"
            "- Prioritize gripping storytelling, candid confessions, sharp debates, and deep conversational insights.\n"
            "- Start IN-MEDIAS-RES right on a provocative question, bold claim, or emotional turn (never small talk or greetings).\n"
            "- Favor 2-speaker back-and-forth exchanges and high-conviction monologues."
        ),
    },
    "value": {
        "key": "value",
        "label": "Value / Money",
        "short_label": "Value",
        "accent_color": "#00E676",  # Emerald Green
        "default_mood": "clean",
        "default_mode": "viral",
        "prioritize_split_screen": False,
        "emphasize_numbers": True,
        "punchy_emphasis": False,
        "prioritize_broll": True,
        "description": "Actionable tips & frameworks, green #00E676 accent, emphasizes numbers & key takeaways.",
        "hook_prompt": (
            "PRESET: VALUE / MONEY / FRAMEWORKS\n"
            "- Prioritize concrete actionable tips, step-by-step frameworks, dollar numbers, career/business leverage, and practical takeaways.\n"
            "- Put exact numbers, dollar amounts, percentages, and framework keywords in `emphasis_words` and `hook_banner_text`.\n"
            "- Skip fluff or vague platitudes with zero actionable value."
        ),
    },
    "hype": {
        "key": "hype",
        "label": "Hype / Motivation",
        "short_label": "Hype",
        "accent_color": "#FF5500",  # Fiery Orange
        "default_mood": "hype",
        "default_mode": "viral",
        "prioritize_split_screen": False,
        "emphasize_numbers": False,
        "punchy_emphasis": True,
        "prioritize_broll": True,
        "description": "Mindset, grit & high-energy hooks (skips directionless noise), orange #FF5500 accent.",
        "hook_prompt": (
            "PRESET: HYPE / MOTIVATION / DISCIPLINE\n"
            "- Prioritize relentless work ethic, obsession, grit, comeback stories, sacrifice, and high-energy mindset breakthroughs.\n"
            "- STRICT SKIP RULE: Completely skip directionless screaming, random gaming chaos, or noise with NO clear mindset/motivation takeaway!\n"
            "- Choose high-conviction power words in `emphasis_words` for punchy subtitle pops."
        ),
    },
    "curiosity": {
        "key": "curiosity",
        "label": "Facts / Curiosity",
        "short_label": "Curiosity",
        "accent_color": "#00F0FF",  # Electric Cyan
        "default_mood": "curious",
        "default_mode": "viral",
        "prioritize_split_screen": False,
        "emphasize_numbers": True,
        "punchy_emphasis": False,
        "prioritize_broll": True,
        "description": "'Did you know' & explainer hooks, cyan #00F0FF accent, prioritizes B-roll inserts.",
        "hook_prompt": (
            "PRESET: FACTS / CURIOSITY / EXPLAINER\n"
            "- Prioritize mind-blowing facts, science/psychology reveals, counter-intuitive history, and 'did you know' curiosity gaps.\n"
            "- Always include 2 clean, concrete `broll_cues` visual search queries matching the concepts being explained.\n"
            "- Hook MUST trigger instant curiosity and pay off with a memorable 'aha!' answer."
        ),
    },
}


# ---------------------------------------------------------------------------
# 2. MOOD ENGINE PROFILES (Color Grade, Music Folder, Ducked Level, SFX)
# ---------------------------------------------------------------------------
MOOD_PROFILES: dict[str, dict[str, Any]] = {
    "dark": {
        "key": "dark",
        "label": "Dark / Cinematic",
        "short_label": "Dark",
        "eq_filter": "eq=contrast=1.07:saturation=1.05:brightness=-0.015",
        "vignette_filter": "vignette=PI/5.5",
        "music_subdir": "dark",
        "fallback_music_mood": "cinematic_story",
        "music_db": -23.0,
        "allow_music": True,
        "sfx_db": -16.0,
        "sfx_intensity": "moderate",
        "description": "Moody contrast + subtle vignette, cinematic bed (-23 dB ducked).",
    },
    "hype": {
        "key": "hype",
        "label": "Hype / Energetic",
        "short_label": "Hype",
        "eq_filter": "eq=contrast=1.10:saturation=1.15:brightness=0.0",
        "vignette_filter": "vignette=PI/6.5",
        "music_subdir": "hype",
        "fallback_music_mood": "hype",
        "music_db": -22.0,
        "allow_music": True,
        "sfx_db": -14.5,
        "sfx_intensity": "high",
        "description": "Punchy contrast/saturation, energetic bed (-22 dB ducked) + crisp whoosh/pop SFX.",
    },
    "clean": {
        "key": "clean",
        "label": "Clean / Calm",
        "short_label": "Clean",
        "eq_filter": "eq=contrast=1.04:saturation=1.06:brightness=0.01",
        "vignette_filter": "",
        "music_subdir": "clean",
        "fallback_music_mood": "podcast_ambient",
        "music_db": -25.0,
        "allow_music": True,
        "sfx_db": -17.5,
        "sfx_intensity": "minimal",
        "description": "Balanced natural look, soft ambient/lo-fi bed (-25 dB ducked), minimal SFX.",
    },
    "curious": {
        "key": "curious",
        "label": "Curious / Tech",
        "short_label": "Curious",
        "eq_filter": "eq=contrast=1.05:saturation=1.08:brightness=0.01,colorbalance=bs=0.04:bm=0.02",
        "vignette_filter": "",
        "music_subdir": "curious",
        "fallback_music_mood": "cinematic_story",
        "music_db": -24.0,
        "allow_music": True,
        "sfx_db": -16.0,
        "sfx_intensity": "light",
        "description": "Crisp cool-neutral tint, ambient/synth bed (-24 dB ducked).",
    },
    "raw": {
        "key": "raw",
        "label": "Raw / No Music",
        "short_label": "Raw",
        "eq_filter": "eq=contrast=1.02:saturation=1.03:brightness=0.0",
        "vignette_filter": "",
        "music_subdir": "",
        "fallback_music_mood": "none",
        "music_db": -99.0,
        "allow_music": False,
        "sfx_db": -18.0,
        "sfx_intensity": "none",
        "description": "Natural color, NO background music, voice-focused audio mastering only.",
    },
}


# ---------------------------------------------------------------------------
# 3. MODE ENGINE PROFILES (Editing Intensity, Jump-Cuts, Zooms, Banner, B-Roll)
# ---------------------------------------------------------------------------
MODE_PROFILES: dict[str, dict[str, Any]] = {
    "viral": {
        "key": "viral",
        "label": "Viral / Retention Max",
        "short_label": "Viral",
        "enable_jump_cuts": True,
        "jump_cut_gap_sec": 0.35,   # Trim dead air > 0.35s (0.08s buffer each side)
        "keep_pause_sec": 0.16,
        "enable_hook_banner": True,
        "hook_banner_sec": 3.5,
        "enable_zooms": True,
        "max_zoom": 1.12,
        "zoom_style": "punch_in",
        "auto_zoom_interval": 6.0,
        "enable_broll": True,
        "enable_emojis": False,
        "enable_sfx": True,
        "max_sfx": 5,
        "enable_depth_layer": True,
        "depth_max_beats": 2,
        "caption_preset": "hormozi_pop",
        "description": "Trim dead air >0.35s (15ms crossfade), 3.5s hook banner, 1.12x zooms, Pexels B-roll & SFX.",
    },
    "clean_pro": {
        "key": "clean_pro",
        "label": "Clean Pro",
        "short_label": "Clean Pro",
        "enable_jump_cuts": True,
        "jump_cut_gap_sec": 0.60,   # Trim only long pauses > 0.60s
        "keep_pause_sec": 0.16,
        "enable_hook_banner": False,
        "hook_banner_sec": 0.0,
        "enable_zooms": True,
        "max_zoom": 1.06,
        "zoom_style": "slow_push",
        "auto_zoom_interval": 11.0,
        "enable_broll": False,      # Skip B-roll for crisp broadcast polish
        "enable_emojis": False,
        "enable_sfx": True,
        "max_sfx": 2,
        "enable_depth_layer": True,
        "depth_max_beats": 1,
        "caption_preset": "clean_podcast",
        "description": "Trim pauses >0.60s, smooth EMA + 2-speaker split >1.5s, subtle 1.06x zooms, no B-roll.",
    },
    "story": {
        "key": "story",
        "label": "Story / Dramatic",
        "short_label": "Story",
        "enable_jump_cuts": False,  # Preserve dramatic timing & pauses
        "jump_cut_gap_sec": 99.0,
        "keep_pause_sec": 0.20,
        "enable_hook_banner": True,
        "hook_banner_sec": 2.8,
        "enable_zooms": True,
        "max_zoom": 1.07,
        "zoom_style": "slow_push",  # Slow cinematic push-in on climax lines
        "auto_zoom_interval": 10.0,
        "enable_broll": False,      # Never break emotional storytelling with stock B-roll
        "enable_emojis": False,     # Never drop floating emojis onto emotional story frames
        "enable_sfx": True,
        "max_sfx": 2,
        "enable_depth_layer": True,
        "depth_max_beats": 1,
        "caption_preset": "clean_podcast",
        "description": "No jump-cuts (preserves dramatic pauses), slow climax zoom-ins, cinematic pacing.",
    },
    "raw": {
        "key": "raw",
        "label": "Raw / Authentic",
        "short_label": "Raw",
        "enable_jump_cuts": False,  # No jump-cuts
        "jump_cut_gap_sec": 99.0,
        "keep_pause_sec": 0.20,
        "enable_hook_banner": False,  # No top hook banner
        "hook_banner_sec": 0.0,
        "enable_zooms": False,        # No artificial zooms
        "max_zoom": 1.0,
        "zoom_style": "none",
        "auto_zoom_interval": 0.0,
        "enable_broll": False,        # No B-roll
        "enable_emojis": False,       # No floating emojis
        "enable_sfx": False,          # No heavy SFX
        "max_sfx": 0,
        "enable_depth_layer": False,
        "depth_max_beats": 0,
        "caption_preset": "clean_podcast",
        "description": "No jump-cuts, no banner, no B-roll/SFX — clean framing, safe subtitles & audio mastering only.",
    },
}


# Backward-compatibility bridge if an older clip references one of the earlier channel preset keys
LEGACY_PRESET_MAP: dict[str, tuple[str, str, str]] = {
    "podcast_master": ("podcast", "dark", "clean_pro"),
    "learn_earn": ("value", "clean", "viral"),
    "change_u": ("hype", "hype", "viral"),
    "knowledge_booster": ("curiosity", "curious", "viral"),
}


def resolve_preset_profile(key: str | None) -> dict[str, Any] | None:
    k = str(key or "").strip().lower()
    if k in CONTENT_PRESETS:
        return CONTENT_PRESETS[k]
    if k in LEGACY_PRESET_MAP:
        return CONTENT_PRESETS[LEGACY_PRESET_MAP[k][0]]
    return None


def resolve_mood_profile(key: str | None) -> dict[str, Any] | None:
    k = str(key or "").strip().lower()
    return MOOD_PROFILES.get(k)


def resolve_mode_profile(key: str | None) -> dict[str, Any] | None:
    k = str(key or "").strip().lower()
    return MODE_PROFILES.get(k)


def list_preset_choices() -> list[dict[str, Any]]:
    return [CONTENT_PRESETS[k] for k in ("podcast", "value", "hype", "curiosity")]


def list_mood_choices() -> list[dict[str, Any]]:
    return [MOOD_PROFILES[k] for k in ("dark", "hype", "clean", "curious", "raw")]


def list_mode_choices() -> list[dict[str, Any]]:
    return [MODE_PROFILES[k] for k in ("viral", "clean_pro", "story", "raw")]
