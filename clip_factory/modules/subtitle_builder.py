from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import settings


def _format_ass_time(seconds: float) -> str:
    sec = max(0.0, seconds)
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    secs = int(sec % 60)
    centis = int(round((sec - int(sec)) * 100))
    if centis >= 100:
        secs += 1
        centis = 0
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _group_words_into_chunks(
    words: list[dict[str, Any]],
    max_words: int = 3,
    max_chars: int = 18,
    max_pause_sec: float = 0.38,
) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    char_count = 0

    for w in words:
        token = str(w.get("word", "")).strip()
        if not token:
            continue
        if current:
            gap = float(w["start"]) - float(current[-1]["end"])
            if (
                len(current) >= max_words
                or (char_count + len(token) + 1) > max_chars
                or gap > max_pause_sec
            ):
                chunks.append(current)
                current = []
                char_count = 0

        current.append(w)
        char_count += len(token) + 1

    if current:
        chunks.append(current)
    return chunks


POWER_POSITIVE_WORDS = {
    "SECRET", "SECRETS", "TRUTH", "MILLION", "MILLIONS", "BILLION", "BILLIONS",
    "THOUSAND", "HUNDRED", "MONEY", "RICH", "WEALTH", "SUCCESS", "FREE", "BEST",
    "WIN", "WINNING", "PROFIT", "GROWTH", "VIRAL", "GENIUS", "INSANE", "CRAZY",
    "FAST", "FIRST", "ALWAYS", "EXACTLY", "HUGE", "MASSIVE", "POWER", "GOLD",
}
POWER_WARNING_WORDS = {
    "NEVER", "STOP", "DON'T", "DONT", "MISTAKE", "MISTAKES", "FAIL", "FAILED",
    "FAILURE", "WORST", "DEAD", "LOST", "LOSE", "BROKE", "TRAP", "LIE", "LIES",
    "WRONG", "WARNING", "ZERO", "NOBODY", "QUIT", "SCAM", "DANGER", "AVOID",
    "BROKEN", "DESTROY", "KILL", "KILLED",
}


def _classify_word_color(word_upper: str, default_highlight_bgr: str) -> tuple[str, int]:
    """
    Hormozi-style power-word color psychology:
      - Money / numbers / positive impact words -> electric green (&H0055FF44&) + stronger pop
      - Warning / contrast / negative words     -> punchy coral-red (&H004B4BFF&) + stronger pop
      - Regular active words                    -> primary gold/yellow (or sample style color)
    """
    clean = word_upper.strip(".,!?;:\"'()[]")
    if not clean:
        return default_highlight_bgr, 110
    if "$" in clean or "%" in clean or any(ch.isdigit() for ch in clean) or clean in POWER_POSITIVE_WORDS:
        return "&H0055FF44&", 114
    if clean in POWER_WARNING_WORDS:
        return "&H004B4BFF&", 114
    return default_highlight_bgr, 110


CAPTION_EMOJI_MAP: dict[str, str] = {
    # Money & business
    "MONEY": "💰", "DOLLAR": "💰", "DOLLARS": "💰", "MILLION": "💰", "MILLIONS": "💰",
    "BILLION": "💰", "BILLIONS": "💰", "RICH": "💰", "WEALTH": "💰", "PROFIT": "💰",
    "CASH": "💰", "PAID": "💰", "INCOME": "💰", "SALARY": "💰",
    # High energy & viral
    "FIRE": "🔥", "VIRAL": "🔥", "INSANE": "🔥", "CRAZY": "🔥", "HUGE": "🔥",
    "MASSIVE": "🔥", "AMAZING": "🔥", "UNREAL": "🔥",
    # Shock & secrets
    "SECRET": "🤯", "SECRETS": "🤯", "SHOCKING": "🤯", "UNBELIEVABLE": "🤯",
    "TRUTH": "🤯", "MIND": "🤯",
    # Growth & speed
    "GROW": "🚀", "GROWTH": "🚀", "SCALE": "🚀", "FAST": "🚀", "LAUNCH": "🚀",
    "FUTURE": "🚀", "STARTUP": "🚀", "BUILD": "🚀", "BUILDING": "🚀",
    # Ideas & lessons
    "IDEA": "💡", "SMART": "💡", "GENIUS": "💡", "LEARN": "💡", "LESSON": "💡",
    "STRATEGY": "💡", "ADVICE": "💡", "MINDSET": "💡", "SKILL": "💡",
    # Brain & focus
    "BRAIN": "🧠", "THINK": "🧠", "THINKING": "🧠", "FOCUS": "🧠", "PSYCHOLOGY": "🧠",
    # Success & wins
    "WIN": "🏆", "WINNING": "🏆", "BEST": "🏆", "SUCCESS": "🏆", "CHAMPION": "🏆",
    "LEADER": "🏆", "LEADERSHIP": "🏆",
    # Warnings & mistakes
    "STOP": "⚠️", "NEVER": "⚠️", "MISTAKE": "⚠️", "MISTAKES": "⚠️", "WARNING": "⚠️",
    "DANGER": "⚠️", "FAIL": "⚠️", "FAILED": "⚠️", "WRONG": "⚠️", "TRAP": "⚠️",
    "SCAM": "⚠️", "LOST": "⚠️", "BROKE": "⚠️",
    # Humor
    "FUNNY": "😂", "LAUGH": "😂", "LAUGHING": "😂", "JOKE": "😂", "HILARIOUS": "😂",
    # Time
    "TIME": "⏱️", "YEARS": "⏱️", "HOURS": "⏱️", "MINUTES": "⏱️", "SECONDS": "⏱️",
    # Heart & loyalty
    "LOVE": "❤️", "HEART": "❤️", "FAMILY": "❤️", "LOYAL": "❤️", "LOYALTY": "❤️",
    # Precision / goal
    "EXACTLY": "🎯", "TARGET": "🎯", "GOAL": "🎯", "RESULT": "🎯", "RESULTS": "🎯",
}


def _remap_time(t: float, time_map: list[tuple[float, float, float]] | None) -> float | None:
    """Map an original clip-relative timestamp through a dead-air-tightened segment map."""
    if not time_map:
        return t
    for orig_s, orig_e, new_s in time_map:
        if orig_s - 0.05 <= t <= orig_e + 0.05:
            return new_s + max(0.0, min(orig_e - orig_s, t - orig_s))
    # Snap to nearest segment boundary if word touched a trimmed pause
    best_t = None
    best_d = 1e9
    for orig_s, orig_e, new_s in time_map:
        if t < orig_s and (orig_s - t) < best_d:
            best_d = orig_s - t
            best_t = new_s
        elif t > orig_e and (t - orig_e) < best_d:
            best_d = t - orig_e
            best_t = new_s + (orig_e - orig_s)
    return best_t


def extract_caption_emoji_cues(
    transcript_path: str | Path,
    start_sec: float,
    end_sec: float,
    *,
    max_emojis: int = 4,
    min_gap_sec: float = 7.5,
    content_style: str = "podcast",
    time_map: list[tuple[float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """
    Pick occasional, tasteful full-color emoji pop-in cues synced to high-impact caption chunks.
    Spaced >= 7.5s apart (max 4 per clip) and never repeating the same emoji back-to-back.
    """
    try:
        data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    except Exception:
        return []
    raw_words = data.get("words", [])
    clip_words: list[dict[str, Any]] = []
    for w in raw_words:
        ws = float(w["start"])
        we = float(w["end"])
        if we <= start_sec or ws >= end_sec:
            continue
        rel_start = max(0.0, ws - start_sec)
        rel_end = max(rel_start + 0.05, min(end_sec - start_sec, we - start_sec))
        if time_map:
            ms = _remap_time(rel_start, time_map)
            me = _remap_time(rel_end, time_map)
            if ms is None or me is None:
                continue
            rel_start, rel_end = ms, max(ms + 0.05, me)
        clip_words.append({"word": str(w["word"]).strip().upper(), "start": rel_start, "end": rel_end})

    chunks = _group_words_into_chunks(clip_words)
    cues: list[dict[str, Any]] = []
    last_t = -99.0
    last_emoji = ""

    for chunk in chunks:
        if len(cues) >= max_emojis:
            break
        ch_start = float(chunk[0]["start"])
        ch_end = float(chunk[-1]["end"])
        # Skip the very first 2.5s (hook banner owns the top) and keep wide spacing so it's never spammy
        if ch_start < 2.2 or (ch_start - last_t) < min_gap_sec:
            continue

        matched_emoji = ""
        for item in chunk:
            tok = item["word"].strip(".,!?;:\"'()[]")
            if "$" in tok:
                matched_emoji = "💰"
                break
            if tok in CAPTION_EMOJI_MAP:
                cand = CAPTION_EMOJI_MAP[tok]
                # Avoid goofy laugh emoji on formal news/business interviews
                if content_style == "interview_news" and cand == "😂":
                    continue
                matched_emoji = cand
                break

        if not matched_emoji or matched_emoji == last_emoji:
            continue

        dur = max(0.85, min(1.55, (ch_end - ch_start) + 0.30))
        cues.append({
            "emoji": matched_emoji,
            "at_sec": round(ch_start, 3),
            "end_sec": round(ch_start + dur, 3),
        })
        last_t = ch_start
        last_emoji = matched_emoji

    return cues


def _hex_to_ass_bgr(hex_color: str, fallback: str = "&H0000F0FF&") -> str:
    """Convert #RRGGBB hex color into ASS &H00BBGGRR& format."""
    h = (hex_color or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            rr, gg, bb = h[0:2], h[2:4], h[4:6]
            int(h, 16)
            return f"&H00{bb.upper()}{gg.upper()}{rr.upper()}&"
        except ValueError:
            pass
    return fallback


def build_animated_ass(
    transcript_path: str | Path,
    start_sec: float,
    end_sec: float,
    clip_id: int,
    *,
    font_name: str = "Montserrat ExtraBold",
    highlight_color_bgr: str = "&H0000F0FF&",  # Bright gold/yellow in ASS BBGGRR
    base_color_bgr: str = "&H00FFFFFF&",
    sample_style: dict[str, Any] | None = None,
    time_map: list[tuple[float, float, float]] | None = None,
) -> Path:
    """
    Generate a word-level animated .ass subtitle file with universal Shorts/TikTok safe zones
    and 4 brief-matched presets: hormozi_pop | submagic_pill | clean_podcast | editorial_minimal.
    """
    settings.ensure_directories()

    # Universal Shorts + TikTok safe zone defaults (clears bottom UI & right-side engagement buttons!)
    margin_v = 590
    margin_l = 85
    margin_r = 165
    speaker_credit = ""
    preset = "hormozi_pop"
    if sample_style:
        if sample_style.get("caption_color_hex"):
            highlight_color_bgr = _hex_to_ass_bgr(str(sample_style["caption_color_hex"]), highlight_color_bgr)
        pos = str(sample_style.get("caption_position") or "bottom").lower()
        if pos == "middle":
            margin_v = 800
        elif pos == "upper_middle":
            margin_v = 1020
        else:
            margin_v = 590
        speaker_credit = str(sample_style.get("speaker_credit_text") or "").strip()
        raw_preset = str(sample_style.get("caption_preset") or sample_style.get("caption_style") or "").lower()
        if "pill" in raw_preset or "boxed" in raw_preset or "submagic" in raw_preset:
            preset = "submagic_pill"
        elif "clean" in raw_preset or "minimal_white" in raw_preset:
            preset = "clean_podcast"
        elif "editorial" in raw_preset:
            preset = "editorial_minimal"

    # Style tuning per preset
    use_uppercase = preset in ("hormozi_pop", "submagic_pill")
    font_size = 78 if preset == "hormozi_pop" else 74 if preset == "submagic_pill" else 68 if preset == "clean_podcast" else 62
    border_style = 1
    outline_px = 7 if preset == "hormozi_pop" else 6 if preset == "submagic_pill" else 4
    shadow_px = 4 if preset in ("hormozi_pop", "clean_podcast") else 2
    back_color = "&H80000000&"
    if preset == "submagic_pill":
        border_style = 3  # Opaque pill box behind active subtitle block
        back_color = "&H28101018&"
        outline_px = 14

    data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    raw_words = data.get("words", [])

    # Slice and rebase word timestamps to clip start (and remap through silence-tightening map if active)
    clip_words: list[dict[str, Any]] = []
    for w in raw_words:
        ws = float(w["start"])
        we = float(w["end"])
        if we <= start_sec or ws >= end_sec:
            continue
        rel_start = max(0.0, ws - start_sec)
        rel_end = max(rel_start + 0.05, min(end_sec - start_sec, we - start_sec))
        if time_map:
            ms = _remap_time(rel_start, time_map)
            me = _remap_time(rel_end, time_map)
            if ms is None or me is None:
                continue
            rel_start, rel_end = ms, max(ms + 0.05, me)
        raw_tok = str(w["word"]).strip()
        clip_words.append(
            {
                "word": raw_tok.upper() if use_uppercase else raw_tok,
                "start": rel_start,
                "end": rel_end,
            }
        )

    chunks = _group_words_into_chunks(
        clip_words,
        max_words=4 if preset == "clean_podcast" else 3,
        max_chars=22 if preset == "clean_podcast" else 18,
    )

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {settings.output_width}
PlayResY: {settings.output_height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{base_color_bgr},{highlight_color_bgr},&H00000000&,{back_color},-1,0,0,0,100,100,0,0,{border_style},{outline_px},{shadow_px},2,{margin_l},{margin_r},{margin_v},1
Style: Credit,{font_name},34,&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H80000000&,-1,0,0,0,100,100,0,0,1,4,2,2,{margin_l},{margin_r},{max(220, margin_v - 95)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    if speaker_credit:
        total_clip_dur = (time_map[-1][2] + (time_map[-1][1] - time_map[-1][0])) if time_map else max(1.0, end_sec - start_sec)
        safe_credit = _escape_ass_text(speaker_credit)
        events.append(
            f"Dialogue: 0,0:00:00.00,{_format_ass_time(total_clip_dur)},Credit,,0,0,0,,{{\\an2}}{safe_credit}"
        )
    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            ev_start = float(active_word["start"])
            if active_idx + 1 < len(chunk):
                ev_end = max(ev_start + 0.04, float(chunk[active_idx + 1]["start"]))
            else:
                ev_end = max(ev_start + 0.08, float(active_word["end"]))

            # Pop-in animation on first word of chunk (clean subtle fade for editorial/clean_podcast)
            if active_idx == 0:
                if preset in ("clean_podcast", "editorial_minimal"):
                    anim_prefix = r"{\an2\fscx95\fscy95\t(0,80,\fscx100\fscy100)}"
                else:
                    anim_prefix = r"{\an2\fscx84\fscy84\t(0,85,\fscx106\fscy106)\t(85,150,\fscx100\fscy100)}"
            else:
                anim_prefix = r"{\an2}"

            rendered_tokens: list[str] = []
            for idx, item in enumerate(chunk):
                safe_word = _escape_ass_text(item["word"])
                if idx == active_idx:
                    if preset == "clean_podcast":
                        word_color, pop_scale = highlight_color_bgr, 104
                    elif preset == "editorial_minimal":
                        word_color, pop_scale = "&H00FFFFFF&", 103
                    else:
                        word_color, pop_scale = _classify_word_color(item["word"].upper(), highlight_color_bgr)
                    rendered_tokens.append(
                        f"{{\\c{word_color}\\fscx{pop_scale}\\fscy{pop_scale}}}{safe_word}{{\\c{base_color_bgr}\\fscx100\\fscy100}}"
                    )
                else:
                    rendered_tokens.append(safe_word)

            line_text = anim_prefix + " ".join(rendered_tokens)
            events.append(
                f"Dialogue: 0,{_format_ass_time(ev_start)},{_format_ass_time(ev_end)},Default,,0,0,0,,{line_text}"
            )

    out_path = settings.subtitles_dir / f"clip_{clip_id}.ass"
    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_path
