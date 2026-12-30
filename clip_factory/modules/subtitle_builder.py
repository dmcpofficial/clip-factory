from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import settings


# Heavy profanity guard for Shorts/TikTok distribution safety (F-word, S-word & severe slurs)
_HEAVY_PROFANITY_RE = re.compile(
    r"(?i)^([^A-Za-z]*)(motherfuck\w*|fuck\w*|bullshit\w*|shit\w*|cunt\w*)([^A-Za-z]*)$"
)

# Pure spoken hesitation fillers dropped from burned captions
_SPOKEN_FILLER_DROP = {"um", "uh", "uhh", "umm", "erm", "er", "uhm"}
# Casual filler words that should NEVER receive bright accent highlight / pop-scale
_NO_HIGHLIGHT_FILLERS = {"like", "um", "uh", "uhh", "umm", "erm"}


def is_heavy_profanity(token: str) -> bool:
    return bool(_HEAVY_PROFANITY_RE.match((token or "").strip()))


def mask_profanity_token(token: str) -> str:
    """Mask heavy profanity while keeping readability & punctuation (e.g. 'fucking,' -> 'f***ing,', 'shit' -> 'sh*t')."""
    m = _HEAVY_PROFANITY_RE.match((token or "").strip())
    if not m:
        return token
    pre, core, post = m.group(1), m.group(2), m.group(3)
    low = core.lower()
    if low.startswith("motherfuck"):
        suffix = core[10:]
        masked = f"{core[0]}***{suffix}"
    elif low.startswith("fuck"):
        suffix = core[4:]
        masked = f"{core[0]}***{suffix}"
    elif low.startswith("bullshit"):
        suffix = core[8:]
        masked = f"{core[:6]}*{core[7]}{suffix}"
    elif low.startswith("shit"):
        suffix = core[4:]
        masked = f"{core[:2]}*{core[3]}{suffix}"
    elif low.startswith("cunt"):
        suffix = core[4:]
        masked = f"{core[0]}***{suffix}"
    else:
        masked = f"{core[0]}***"
    return f"{pre}{masked}{post}"


def find_profanity_mute_windows(
    words: list[dict[str, Any]],
    min_mute_sec: float = 0.25,
) -> list[tuple[float, float]]:
    """
    Return merged (start_sec, end_sec) mute windows (>= 250ms each) for heavy profanity tokens
    so FFmpeg can cleanly dip/mute them in the audio track without throttling Shorts/TikTok reach.
    """
    raw: list[tuple[float, float]] = []
    for w in words or []:
        if not is_heavy_profanity(str(w.get("word") or "")):
            continue
        ws = float(w.get("start", 0.0))
        we = float(w.get("end", ws + 0.20))
        dur = we - ws
        if dur < min_mute_sec:
            pad = (min_mute_sec - dur) / 2.0
            ws = max(0.0, ws - pad)
            we = we + pad
        else:
            ws = max(0.0, ws - 0.03)
            we = we + 0.03
        raw.append((round(ws, 3), round(we, 3)))
    if not raw:
        return []
    raw.sort()
    merged: list[tuple[float, float]] = [raw[0]]
    for s, e in raw[1:]:
        ps, pe = merged[-1]
        if s <= pe + 0.08:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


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


def _remap_time(t: float, time_map: list[tuple[Any, ...]] | None) -> float | None:
    """Map an original clip-relative timestamp through a dead-air/multi-segment map."""
    if not time_map:
        return t
    for entry in time_map:
        orig_s, orig_e, new_s = float(entry[0]), float(entry[1]), float(entry[2])
        if orig_s - 0.05 <= t <= orig_e + 0.05:
            return new_s + max(0.0, min(orig_e - orig_s, t - orig_s))
    # Snap to nearest segment boundary if word touched a trimmed pause
    best_t = None
    best_d = 1e9
    for entry in time_map:
        orig_s, orig_e, new_s = float(entry[0]), float(entry[1]), float(entry[2])
        if t < orig_s and (orig_s - t) < best_d:
            best_d = orig_s - t
            best_t = new_s
        elif t > orig_e and (t - orig_e) < best_d:
            best_d = t - orig_e
            best_t = new_s + (orig_e - orig_s)
    return best_t


def format_words_for_editor(words: list[dict[str, Any]]) -> str:
    """Format clip-relative word timestamps into clean editable chunk lines: `[0.00-1.45] Word one two`."""
    chunks = _group_words_into_chunks(words, max_words=4, max_chars=28, max_pause_sec=0.45)
    lines: list[str] = []
    for ch in chunks:
        s = float(ch[0]["start"])
        e = float(ch[-1]["end"])
        txt = " ".join(str(w.get("word") or "").strip() for w in ch if str(w.get("word") or "").strip())
        if txt:
            lines.append(f"[{s:.2f}-{e:.2f}] {txt}")
    return "\n".join(lines)


def parse_edited_subtitle_lines(
    edited_text: str,
    fallback_words: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Parse user-edited subtitle lines `[start-end] words...` back into word-level timestamps.
    When a line preserves the original word count, original per-word timestamps are kept 1:1;
    when words are added/removed, timestamps are evenly interpolated across `[start, end]`.
    """
    import re as _re

    orig_words = list(fallback_words or [])
    result: list[dict[str, Any]] = []
    line_re = _re.compile(r"^\s*\[(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\]\s*(.+?)\s*$")
    for raw_line in (edited_text or "").splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        m = line_re.match(ln)
        if not m:
            continue
        ls, le, body = float(m.group(1)), float(m.group(2)), m.group(3).strip()
        if le <= ls:
            le = ls + 0.30
        tokens = [t for t in body.split() if t]
        if not tokens:
            continue
        # Match existing words inside this time window to keep exact per-word timing when count matches
        window_orig = [
            w for w in orig_words
            if float(w.get("start", 0.0)) >= (ls - 0.08) and float(w.get("end", 0.0)) <= (le + 0.08)
        ]
        if len(window_orig) == len(tokens):
            for tok, ow in zip(tokens, window_orig):
                result.append({
                    "word": tok,
                    "start": round(float(ow["start"]), 3),
                    "end": round(float(ow["end"]), 3),
                })
        else:
            step = max(0.06, (le - ls) / len(tokens))
            for idx, tok in enumerate(tokens):
                ws = ls + idx * step
                we = min(le, ws + step)
                result.append({
                    "word": tok,
                    "start": round(ws, 3),
                    "end": round(max(ws + 0.05, we), 3),
                })
    return result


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
    highlight_color_bgr: str = "&H0000E6FF&",  # Bright yellow (#FFE600) in ASS BBGGRR
    base_color_bgr: str = "&H00FFFFFF&",
    sample_style: dict[str, Any] | None = None,
    time_map: list[tuple[Any, ...]] | None = None,
    emphasis_words: list[str] | None = None,
    accent_color_hex: str | None = None,
    content_preset_key: str | None = None,
    words_override: list[dict[str, Any]] | None = None,
    words_are_relative: bool = False,
    speed_factor: float = 1.0,
    trim_start_offset: float = 0.0,
    trim_max_dur: float | None = None,
    out_rendered_words: list[dict[str, Any]] | None = None,
    out_profanity_windows: list[tuple[float, float]] | None = None,
    lift_margin_v: int | None = None,
) -> Path:
    """
    Generate a word-level animated .ass subtitle file with strict YouTube Shorts & TikTok safe zones:
      - 2-3 words max per chunk, positioned at ~70% height (MarginV=576 on 1920px -> 68-72% safe zone)
      - Generous side margins (MarginL=100, MarginR=175) keeping clear of right-side Like/Comment column
      - Active word pops in channel accent color; `emphasis_words` render larger & bolder (122% scale).
    """
    settings.ensure_directories()

    # Strict Shorts + TikTok safe zone defaults (~70% height = 576px from bottom; clears right action bar)
    margin_v = 576
    margin_l = 100
    margin_r = 175
    speaker_credit = ""
    preset = "hormozi_pop"
    if accent_color_hex:
        highlight_color_bgr = _hex_to_ass_bgr(str(accent_color_hex), highlight_color_bgr)
    if sample_style:
        if not accent_color_hex and sample_style.get("caption_color_hex"):
            highlight_color_bgr = _hex_to_ass_bgr(str(sample_style["caption_color_hex"]), highlight_color_bgr)
        pos = str(sample_style.get("caption_position") or "bottom").lower()
        if pos == "middle":
            margin_v = 800
        elif pos == "upper_middle":
            margin_v = 1020
        else:
            margin_v = 576
        speaker_credit = str(sample_style.get("speaker_credit_text") or "").strip()
        raw_preset = str(sample_style.get("caption_preset") or sample_style.get("caption_style") or "").lower()
        if "pill" in raw_preset or "boxed" in raw_preset or "submagic" in raw_preset:
            preset = "submagic_pill"
        elif "clean" in raw_preset or "minimal_white" in raw_preset:
            preset = "clean_podcast"
        elif "editorial" in raw_preset:
            preset = "editorial_minimal"
    if lift_margin_v is not None and int(lift_margin_v) > margin_v:
        margin_v = int(lift_margin_v)

    # Normalized emphasis word set from Gemini (`emphasis_words` pop larger & bolder!)
    emphasis_set = {
        str(w).strip(".,!?;:\"'()[] ").upper()
        for w in (emphasis_words or [])
        if str(w).strip()
    }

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

    if words_override is not None:
        raw_words = list(words_override)
    else:
        data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
        raw_words = data.get("words", [])

    # Slice and rebase word timestamps to clip start (and remap through silence/stitch map if active)
    clip_words: list[dict[str, Any]] = []
    eff_speed = max(1.0, float(speed_factor or 1.0))
    for w in raw_words:
        ws = float(w["start"])
        we = float(w["end"])
        if words_are_relative:
            rel_start = ws - trim_start_offset
            rel_end = we - trim_start_offset
            if rel_end <= 0.02:
                continue
            if trim_max_dur is not None and rel_start >= trim_max_dur:
                continue
            rel_start = max(0.0, rel_start)
            rel_end = max(rel_start + 0.05, min(trim_max_dur, rel_end) if trim_max_dur is not None else rel_end)
        else:
            if we <= start_sec or ws >= end_sec:
                continue
            rel_start = max(0.0, ws - start_sec)
            rel_end = max(rel_start + 0.05, min(end_sec - start_sec, we - start_sec))
            if time_map:
                # Skip words that fell inside a cut-out tangent gap (> 0.6s away from any kept segment)
                inside_any = any(
                    (float(seg[0]) - 0.12) <= rel_start <= (float(seg[1]) + 0.12)
                    for seg in time_map
                )
                if not inside_any:
                    continue
                ms = _remap_time(rel_start, time_map)
                me = _remap_time(rel_end, time_map)
                if ms is None or me is None:
                    continue
                rel_start, rel_end = ms, max(ms + 0.05, me)
            rel_start = rel_start / eff_speed
            rel_end = max(rel_start + 0.05, rel_end / eff_speed)
            if trim_start_offset > 0.0:
                rel_start -= trim_start_offset
                rel_end -= trim_start_offset
                if rel_end <= 0.02:
                    continue
                rel_start = max(0.0, rel_start)
            if trim_max_dur is not None:
                if rel_start >= trim_max_dur:
                    continue
                rel_end = max(rel_start + 0.05, min(trim_max_dur, rel_end))

        raw_tok = str(w["word"]).strip()
        if not raw_tok:
            continue
        bare_low = re.sub(r"[^a-zA-Z0-9'-]", "", raw_tok).lower()
        # Drop pure spoken hesitation fillers ("um", "uh", "erm") from burned captions
        if bare_low in _SPOKEN_FILLER_DROP:
            continue
        # Deduplicate consecutive identical words & hyphenated overlap tokens (e.g. "dog-eat-dog" + "dog")
        if clip_words:
            prev_clean = re.sub(r"[^a-zA-Z0-9'-]", "", str(clip_words[-1]["word"])).lower()
            prev_tail = prev_clean.split("-")[-1] if "-" in prev_clean else prev_clean
            if bare_low and (bare_low == prev_clean or ("-" in prev_clean and bare_low == prev_tail)) and (rel_start - float(clip_words[-1]["end"])) <= 0.45:
                clip_words[-1]["end"] = max(float(clip_words[-1]["end"]), rel_end)
                if out_rendered_words:
                    out_rendered_words[-1]["end"] = round(clip_words[-1]["end"], 3)
                continue
        censor_on = bool(getattr(settings, "censor_heavy_profanity", True))
        if censor_on and is_heavy_profanity(raw_tok):
            if out_profanity_windows is not None:
                ws_m, we_m = rel_start, rel_end
                if (we_m - ws_m) < 0.25:
                    pad_m = (0.25 - (we_m - ws_m)) / 2.0
                    ws_m = max(0.0, ws_m - pad_m)
                    we_m = we_m + pad_m
                else:
                    ws_m = max(0.0, ws_m - 0.03)
                    we_m = we_m + 0.03
                out_profanity_windows.append((round(ws_m, 3), round(we_m, 3)))
            display_tok = mask_profanity_token(raw_tok)
        else:
            display_tok = raw_tok
        if out_rendered_words is not None:
            out_rendered_words.append({
                "word": display_tok,
                "start": round(rel_start, 3),
                "end": round(rel_end, 3),
            })
        clip_words.append(
            {
                "word": display_tok.upper() if use_uppercase else display_tok,
                "start": rel_start,
                "end": rel_end,
            }
        )

    # Strict 2-3 words max per chunk for fast mobile readability
    chunks = _group_words_into_chunks(
        clip_words,
        max_words=3,
        max_chars=18,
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
            cp_key = (content_preset_key or "").strip().lower()
            for idx, item in enumerate(chunk):
                safe_word = _escape_ass_text(item["word"])
                clean_tok = item["word"].strip(".,!?;:\"'()[] ").upper()
                is_num_value = (cp_key == "value") and bool(
                    "$" in clean_tok or "%" in clean_tok or any(ch.isdigit() for ch in clean_tok)
                )
                is_emphasis = bool(
                    clean_tok
                    and (
                        is_num_value
                        or clean_tok in emphasis_set
                        or any(ew in clean_tok for ew in emphasis_set if len(ew) >= 4)
                    )
                )
                if idx == active_idx:
                    if clean_tok.lower() in _NO_HIGHLIGHT_FILLERS:
                        # Never highlight casual spoken filler words like "like" in bright yellow/accent
                        rendered_tokens.append(safe_word)
                    else:
                        if is_emphasis:
                            word_color = highlight_color_bgr
                            pop_scale = 124 if cp_key == "hype" else 122
                        elif accent_color_hex:
                            word_color = highlight_color_bgr
                            pop_scale = 114 if cp_key == "hype" else 112
                        elif preset == "clean_podcast":
                            word_color, pop_scale = highlight_color_bgr, 106
                        elif preset == "editorial_minimal":
                            word_color, pop_scale = "&H00FFFFFF&", 104
                        else:
                            word_color, pop_scale = _classify_word_color(item["word"].upper(), highlight_color_bgr)
                        rendered_tokens.append(
                            f"{{\\c{word_color}\\b1\\fscx{pop_scale}\\fscy{pop_scale}}}{safe_word}{{\\c{base_color_bgr}\\fscx100\\fscy100}}"
                        )
                elif is_emphasis:
                    em_idle = 110 if cp_key == "hype" else 108
                    rendered_tokens.append(
                        f"{{\\b1\\fscx{em_idle}\\fscy{em_idle}}}{safe_word}{{\\fscx100\\fscy100}}"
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
