from __future__ import annotations

from typing import Any


CHANNEL_PRESETS: dict[str, dict[str, Any]] = {
    "podcast_master": {
        "key": "podcast_master",
        "display_name": "PodcastMaster",
        "default_slot_code": "ch_01",
        "niche_label": "Podcast / Interviews",
        "accent_color": "#FFE600",  # Bright Yellow
        "music_subdir": "podcast_master",
        "default_music_mood": "cinematic_story",
        "content_style": "podcast",
        "caption_preset": "hormozi_pop",
        "eq_filter": "eq=contrast=1.06:saturation=1.08:brightness=-0.01",
        "vignette_filter": "vignette=PI/6",
        "default_speed": 1.0,
        "badge_bg": "amber",
        "description": "Storytelling, deep insight & behind-the-scenes interview hooks with dark cinematic mood.",
        "ai_niche_prompt": (
            "TARGET CHANNEL: PodcastMaster (Podcasts & Deep Interviews).\n"
            "- Prioritize gripping storytelling, counter-intuitive life/business insights, vulnerable truths, and high-IQ debates.\n"
            "- Hook MUST drop viewers straight into the boldest claim, turning point, or surprising confession.\n"
            "- Skip mundane small talk, sponsor reads, and slow introductions.\n"
            "- Preferred music mood: 'cinematic_story' or 'tension' (subtle dark cinematic bed)."
        ),
    },
    "learn_earn": {
        "key": "learn_earn",
        "display_name": "Learn&Earn",
        "default_slot_code": "ch_03",
        "niche_label": "Earning / Business / Finance",
        "accent_color": "#00E676",  # Emerald Green
        "music_subdir": "learn_earn",
        "default_music_mood": "podcast_ambient",
        "content_style": "podcast",
        "caption_preset": "hormozi_pop",
        "eq_filter": "eq=contrast=1.05:saturation=1.10:brightness=0.01",
        "vignette_filter": "vignette=PI/8",
        "default_speed": 1.0,
        "badge_bg": "emerald",
        "description": "Actionable money, finance, business & high-income skill hooks with crisp upbeat lo-fi/corporate mood.",
        "ai_niche_prompt": (
            "TARGET CHANNEL: Learn&Earn (Earning, Business, Finance & High-Income Skills).\n"
            "- Prioritize concrete money frameworks, revenue numbers, business lessons, career leverage, investing tactics, and actionable steps viewers can apply today.\n"
            "- Highlight specific dollar amounts, percentages, and ROI steps in `emphasis_words` and `hook_banner_text`.\n"
            "- Skip vague motivation with zero practical takeaway.\n"
            "- Preferred music mood: 'podcast_ambient' (upbeat subtle corporate/lo-fi bed)."
        ),
    },
    "change_u": {
        "key": "change_u",
        "display_name": "ChangeU",
        "default_slot_code": "ch_04",
        "niche_label": "Motivation / Discipline",
        "accent_color": "#FF5500",  # Fiery Orange
        "music_subdir": "change_u",
        "default_music_mood": "hype",
        "content_style": "motivational_speech",
        "caption_preset": "hormozi_pop",
        "eq_filter": "eq=contrast=1.10:saturation=1.14:brightness=-0.01",
        "vignette_filter": "vignette=PI/5.2",
        "default_speed": 1.02,
        "badge_bg": "orange",
        "description": "Work ethic, obsession, grit, comeback stories & discipline (skips random gaming/screaming).",
        "ai_niche_prompt": (
            "TARGET CHANNEL: ChangeU (Motivation, Discipline, Work Ethic & Mindset — e.g., MrBeast, IShowSpeed, athletes & founders mindset clips).\n"
            "- Focus STRICTLY on work ethic, obsession, grit, sacrifice, overcoming failure, comeback stories, and high-energy discipline.\n"
            "- STRICT SKIP RULE: Completely skip random gaming clips, screaming, jokes, or chaos with NO clear mindset/discipline takeaway!\n"
            "- Every selected clip must give viewers a punch-in-the-gut lesson about consistency, obsession, or leveling up.\n"
            "- Preferred music mood: 'hype' or 'emotional' (high-energy motivational bed)."
        ),
    },
    "knowledge_booster": {
        "key": "knowledge_booster",
        "display_name": "Knowledge Booster",
        "default_slot_code": "ch_02",
        "niche_label": "Facts / Science / Psychology",
        "accent_color": "#00F0FF",  # Electric Cyan
        "music_subdir": "knowledge_booster",
        "default_music_mood": "cinematic_story",
        "content_style": "interview_news",
        "caption_preset": "hormozi_pop",
        "eq_filter": "eq=contrast=1.05:saturation=1.09:brightness=0.015",
        "vignette_filter": "vignette=PI/7.5",
        "default_speed": 1.0,
        "badge_bg": "cyan",
        "description": "Curiosity, science, psychology & 'did you know' value hooks with curious ambient mood.",
        "ai_niche_prompt": (
            "TARGET CHANNEL: Knowledge Booster (Facts, Science, Psychology & Self-Education).\n"
            "- Prioritize mind-blowing facts, psychology tricks, neuroscience, history reveals, and 'did you know' curiosity gaps.\n"
            "- Hook MUST trigger instant curiosity ('Your brain actually does this when...', '99% of people don't know why...').\n"
            "- Deliver a clear, memorable explanation with a satisfying aha-moment payoff.\n"
            "- Preferred music mood: 'cinematic_story' or 'podcast_ambient' (curious ambient bed)."
        ),
    },
}


def get_channel_preset(preset_key: str | None) -> dict[str, Any] | None:
    if not preset_key:
        return None
    k = str(preset_key).strip().lower()
    return CHANNEL_PRESETS.get(k)


def list_channel_presets() -> list[dict[str, Any]]:
    return [
        CHANNEL_PRESETS["podcast_master"],
        CHANNEL_PRESETS["learn_earn"],
        CHANNEL_PRESETS["change_u"],
        CHANNEL_PRESETS["knowledge_booster"],
    ]
