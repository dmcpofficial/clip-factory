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


def extract_caption_emoji_cues(
    transcript_path: str | Path,
    start_sec: float,
    end_sec: float,
    *,
    max_emojis: int = 4,
    min_gap_sec: float = 7.5,
    content_style: str = "podcast",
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
) -> Path:
    """Generate a word-level animated .ass subtitle file with pop-in + active-word highlight."""
    settings.ensure_directories()

    # Adapt caption color, vertical placement, and persistent speaker credit from SampleStyleBlueprint
    margin_v = 420
    speaker_credit = ""
    if sample_style:
        if sample_style.get("caption_color_hex"):
            highlight_color_bgr = _hex_to_ass_bgr(str(sample_style["caption_color_hex"]), highlight_color_bgr)
        pos = str(sample_style.get("caption_position") or "bottom").lower()
        if pos == "middle":
            margin_v = 760
        elif pos == "upper_middle":
            margin_v = 960
        else:
            margin_v = 420
        speaker_credit = str(sample_style.get("speaker_credit_text") or "").strip()
    data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    raw_words = data.get("words", [])

    # Slice and rebase word timestamps to clip start
    clip_words: list[dict[str, Any]] = []
    for w in raw_words:
        ws = float(w["start"])
        we = float(w["end"])
        if we <= start_sec or ws >= end_sec:
            continue
        rel_start = max(0.0, ws - start_sec)
        rel_end = max(rel_start + 0.05, min(end_sec - start_sec, we - start_sec))
        clip_words.append(
            {
                "word": str(w["word"]).strip().upper(),
                "start": rel_start,
                "end": rel_end,
            }
        )

    chunks = _group_words_into_chunks(clip_words)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {settings.output_width}
PlayResY: {settings.output_height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},84,{base_color_bgr},{highlight_color_bgr},&H00000000&,&H80000000&,-1,0,0,0,100,100,0,0,1,8,4,2,60,60,{margin_v},1
Style: Credit,{font_name},34,&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H80000000&,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{max(140, margin_v - 95)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    if speaker_credit:
        total_clip_dur = max(1.0, end_sec - start_sec)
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

            # Pop-in animation on first word of chunk, subtle active-word pop on subsequent words
            if active_idx == 0:
                anim_prefix = r"{\an2\fscx82\fscy82\t(0,85,\fscx106\fscy106)\t(85,150,\fscx100\fscy100)}"
            else:
                anim_prefix = r"{\an2}"

            rendered_tokens: list[str] = []
            for idx, item in enumerate(chunk):
                safe_word = _escape_ass_text(item["word"])
                if idx == active_idx:
                    word_color, pop_scale = _classify_word_color(item["word"], highlight_color_bgr)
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
