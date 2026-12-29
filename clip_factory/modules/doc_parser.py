from __future__ import annotations

import re
from typing import Any, Literal

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import settings
from modules.account_profile import load_account_profile
from modules.gemini_client import generate_content_with_fallback


EDITOR_CAPABILITIES: dict[str, list[str]] = {
    "can_do": [
        "9:16 vertical crop (1080x1920) with tripod-locked YuNet face + upper-body framing",
        "Parallel 2-speaker split-screen and reaction camera switching (when allowed by campaign rules)",
        "Animated word-level .ass captions (pop-in + active-word highlight)",
        "Dynamic zoom-in, zoom-out, and slow-push camera moves synced with SFX (whoosh, pop, riser, boom)",
        "Contextual B-roll photo cutaways with smooth Ken Burns zoom (when allowed by campaign rules)",
        "Auto-ducked background music via FFmpeg sidechaincompress",
        "Static logo, watermark, or image overlay",
        "Text disclosure overlays (e.g. #ad or disclaimer text)",
        "Hashtags, mentions, and YouTube Shorts title/description formatting",
        "Clipping long YouTube or Google Drive videos by min/max duration",
    ],
    "cannot_do": [
        "Filming original human/UGC footage",
        "Webcam face reactions or talking-head commentary",
        "Recording custom human voiceovers",
        "Using external mobile apps, CapCut templates, or TikTok/IG native filters",
        "Complex 3D or After Effects motion graphics",
    ],
}


class PlatformMentions(BaseModel):
    youtube: list[str] = Field(default_factory=list, description="Required @mentions for YouTube Shorts (e.g. ['@TwinDoctorsTV']).")
    tiktok: list[str] = Field(default_factory=list, description="Required @mentions for TikTok (e.g. ['@the_twin_doctors']).")
    instagram: list[str] = Field(default_factory=list, description="Required @mentions for Instagram Reels (e.g. ['@thetwindoctors_']).")


class DocVisualStyle(BaseModel):
    framing_mode: Literal["vertical_9_16", "split_screen", "square_black_bars", "widescreen_black_bars"] = Field(
        default="vertical_9_16",
        description="Framing layout matching the brief rules & reference images. Use 'square_black_bars' or 'widescreen_black_bars' if brief/images show 1:1 or 16:9 centered with plain black bars top & bottom.",
    )
    caption_preset: Literal["hormozi_pop", "submagic_pill", "clean_podcast", "editorial_minimal"] = Field(
        default="hormozi_pop",
        description="Best matching subtitle template: 'hormozi_pop' (bold uppercase active highlight), 'submagic_pill' (colored box pill behind active word), 'clean_podcast' (crisp white mixed-case with soft shadow), or 'editorial_minimal'.",
    )
    caption_position: Literal["bottom", "middle", "upper_middle"] = Field(default="bottom")
    caption_color_hex: str = Field(default="#FFFF00", description="Active highlight hex color (e.g. #FFFF00, #FFFFFF, #00FF88).")
    uses_top_hook_box: bool = Field(default=False, description="True ONLY if reference images show a bold hook title box at the top.")
    top_hook_box_style: Literal["white_box_black_text", "dark_box_white_text", "none"] = Field(default="none")
    visual_summary: str = Field(default="", description="1-sentence visual look summary from the brief's reference images.")


class RuleVerdict(BaseModel):
    rule: str = Field(description="Concise campaign requirement or constraint from the brief.")
    category: Literal["payout", "account", "editing", "metadata", "submission"] = Field(default="editing")
    status: Literal["CAN", "CHECK", "CANNOT"] = Field(
        description="CAN = automated pipeline handles 100%; CHECK = needs quick human verification or partial caveat; CANNOT = blocking account gate or unsupported editing requirement."
    )
    reason: str = Field(description="Clear 1-sentence explanation of WHY we CAN, must CHECK, or CANNOT do this.")


class CampaignRules(BaseModel):
    campaign_summary: str = Field(default="", description="Short summary of campaign requirements.")
    allows_youtube_shorts: bool = Field(default=True, description="Whether YouTube Shorts are eligible.")
    min_clip_seconds: int = Field(default=15, description="Minimum allowed clip length in seconds.")
    max_clip_seconds: int = Field(default=58, description="Maximum allowed clip length in seconds.")
    required_title_text: str = Field(default="", description="Exact phrase, name, or format required in the video Title/Caption if stated (e.g. 'Tucker Carlson').")
    required_hashtags: list[str] = Field(default_factory=list, description="Exact required #hashtags for title/description (include leading #).")
    forbid_hashtags: bool = Field(
        default=False,
        description="True ONLY if campaign rules explicitly say NO hashtags / do not use #hashtags / zero hashtags.",
    )
    strict_hashtags_only: bool = Field(
        default=False,
        description="True if campaign rules say ONLY use the exact required_hashtags and do NOT add extra hashtags.",
    )
    forbidden_hashtags: list[str] = Field(
        default_factory=list,
        description="Specific #hashtags explicitly forbidden by the campaign (e.g. ['#ad', '#fyp', '#shorts']).",
    )
    target_countries: list[str] = Field(
        default_factory=list,
        description="Target audience countries or regions stated in the campaign brief/rules/requirements (e.g. ['US', 'Canada', 'UK', 'Australia', 'Tier 1']).",
    )
    required_mentions: list[str] = Field(default_factory=list, description="Exact required @mentions or links for YouTube/general posts (include leading @).")
    forbid_mentions: bool = Field(
        default=False,
        description="True ONLY if campaign rules explicitly forbid @mentions or tagging the creator/brand (e.g. 'do not tag us', 'no @mentions', 'never tag @brand').",
    )
    strict_mentions_only: bool = Field(
        default=False,
        description="True if campaign rules say ONLY tag the exact required_mentions and do NOT tag any other accounts.",
    )
    forbidden_mentions: list[str] = Field(
        default_factory=list,
        description="Specific @handles explicitly forbidden to tag (e.g. ['@brandname']).",
    )
    required_mentions_by_platform: PlatformMentions = Field(
        default_factory=PlatformMentions,
        description="Per-platform required @mentions cleanly separated into youtube, tiktok, and instagram lists.",
    )
    required_description_text: str = Field(
        default="",
        description="ONLY literal text, disclosure, or episode URL that must be pasted VERBATIM into every VIDEO description (e.g. 'Full episode: https://...' or '#ad'). NEVER put channel bio rules, account setup instructions, or meta-rules here! Leave empty if none.",
    )
    raw_rules_excerpt: str = Field(default="", description="Verbatim key rules text covering title, caption, description, hashtag, mention, and editing requirements from the web page / Notion / Google Doc.")
    banned_words: list[str] = Field(default_factory=list, description="Forbidden words or topics.")
    requires_logo_or_watermark: bool = Field(default=False, description="Whether a specific logo, watermark, or brand overlay is required or provided for the video.")
    logo_instructions: str = Field(default="", description="Exact logo/watermark placement or style instructions if mentioned.")
    logo_position: Literal["top_right", "top_left", "bottom_right", "bottom_left"] = Field(
        default="top_right",
        description="Preferred corner for the small logo/watermark overlay (default 'top_right' unless rules specify another corner).",
    )
    brand_asset_urls: list[str] = Field(
        default_factory=list,
        description="ONLY Google Drive, Dropbox, or image URLs for VIDEO WATERMARKS / OVERLAY LOGOS (e.g. 'Watermark folder', 'Logo files'). NEVER put 'Profile Pics' or channel avatar folders here!",
    )
    profile_pic_urls: list[str] = Field(
        default_factory=list,
        description="Google Drive / Dropbox links to Channel Profile Pictures / Fan Page Avatars (separate from video watermarks and raw video footage).",
    )
    doc_visual_notes: str = Field(
        default="",
        description="Visual style observations extracted from embedded reference screenshots/images in the Google Doc or Notion brief (watermark corner & size, framing/black bars, caption look, clean vs overlay style).",
    )
    doc_visual_style: DocVisualStyle = Field(
        default_factory=DocVisualStyle,
        description="Structured visual blueprint extracted from the brief's rules and embedded reference images so the video renderer matches the brief automatically.",
    )
    allow_silence_cuts: bool = Field(
        default=True,
        description="True by default (allows tightening dead-air pauses >0.55s for higher retention). Set False if rules say 'never cut or edit speaker words/pauses' or 'raw unedited clip only'.",
    )
    no_clickbait: bool = Field(
        default=False,
        description="True if rules forbid clickbait titles/text, misleading claims, or twisting the speaker's words.",
    )
    forbid_blurred_bg: bool = Field(
        default=False,
        description="True if rules explicitly forbid blurred backgrounds (requiring clean full-frame or plain black bars).",
    )
    editing_guidelines: list[str] = Field(default_factory=list, description="Key editing/retention rules.")
    allow_zoom_sfx: bool = Field(
        default=True,
        description="True by default. Set False ONLY if rules explicitly forbid zoom effects or sound effects (e.g. 'raw clip only', 'no zooms', 'no SFX').",
    )
    allow_broll_overlays: bool = Field(
        default=True,
        description="True by default. Set False ONLY if rules explicitly forbid B-roll photos/videos or stock overlays (e.g. 'no B-roll', 'no stock footage', 'no overlays').",
    )
    allow_camera_switching: bool = Field(
        default=True,
        description="True by default. Set False ONLY if rules explicitly forbid split-screen or camera switching between speakers.",
    )
    allow_background_music: bool = Field(
        default=True,
        description="True by default (uses 0-copyright mood-matched music). Set False ONLY if rules explicitly say 'no music', 'no background music', 'do not add music', or 'original audio only'.",
    )
    submission_window_minutes: int = Field(default=30, description="Max minutes after upload to submit link.")
    min_views_for_payout: int = Field(default=0, description="Minimum views threshold for payout if stated.")
    min_followers_required: int = Field(default=0, description="Minimum followers/subscribers required on the clipper's account before submitting (e.g. 100, 500, 1000). 0 if none stated.")
    min_account_age_days: int = Field(default=0, description="Minimum account age in days required (e.g. 7, 14, 30, 60). 0 if none stated.")
    min_existing_posts_required: int = Field(default=0, description="Minimum existing posts required on the account before first clip (e.g. 5, 10). 0 if none stated.")
    requires_dedicated_fan_page: bool = Field(
        default=False,
        description="True if clips MUST be posted from a fan page / account dedicated exclusively to this creator, show, or brand (rejecting general/multi-creator/personal clipping pages).",
    )
    forbids_new_accounts: bool = Field(
        default=False,
        description="True if rules reject newly created accounts, brand-new channels, or 'accounts made for this campaign'.",
    )
    account_red_flags: list[str] = Field(
        default_factory=list,
        description="Explicit account-eligibility red flags or strict ban rules (e.g. 'Dedicated Fan Page Required', 'Requires 100+ followers', 'Account must be 30+ days old', 'Requires 10+ prior posts', 'New accounts rejected', 'Never message creator').",
    )
    source_media_urls: list[str] = Field(default_factory=list, description="YouTube, Drive, or media links to RAW long-form footage to clip (exclude example/sample clips).")
    example_clip_urls: list[str] = Field(default_factory=list, description="Example/sample clip links provided by the campaign to demonstrate the desired editing style.")


class PlatformPayoutItem(BaseModel):
    platform: str = Field(description="Canonical platform name: YouTube, TikTok, Instagram, X, or Facebook.")
    rpm_usd: float = Field(default=0.0, description="Per 1K views RPM in USD.")
    min_payout_usd: float = Field(default=0.0, description="Minimum payout in USD.")
    max_payout_usd: float = Field(default=0.0, description="Maximum payout in USD.")


class AutoFilledCampaignData(BaseModel):
    name: str = Field(default="Untitled Campaign", description="Campaign title.")
    creator_name: str = Field(default="", description="Creator or brand name.")
    platform_url: str = Field(default="", description="Content Rewards campaign URL.")
    rules_doc_url: str = Field(default="", description="Google Doc rules URL if found.")
    rpm_usd: float = Field(default=0.0, description="Payout RPM in USD per 1,000 views (use YouTube RPM if available).")
    youtube_rpm_usd: float = Field(default=0.0, description="YouTube-specific RPM in USD per 1,000 views.")
    youtube_min_payout_usd: float = Field(default=0.0, description="YouTube-specific minimum payout in USD.")
    total_budget_usd: float = Field(default=0.0, description="Total campaign budget in USD.")
    remaining_budget_usd: float = Field(default=0.0, description="Remaining campaign budget in USD.")
    remaining_budget_pct: float = Field(default=0.0, description="Remaining budget percentage 0-100.")
    min_views_for_payout: int = Field(default=0, description="Minimum views required for payout.")
    allowed_platforms: list[str] = Field(
        default_factory=list,
        description="Canonical allowed platforms list using ONLY: 'YouTube', 'TikTok', 'Instagram', 'X', 'Facebook'.",
    )
    supported_platforms: list[str] = Field(default_factory=list, description="Alias of allowed_platforms.")
    platform_payout_items: list[PlatformPayoutItem] = Field(
        default_factory=list,
        description="Per-platform payout breakdown items if shown on the page.",
    )
    source_media_urls: list[str] = Field(default_factory=list, description="ONLY raw long-form video footage URLs (YouTube/Drive/Dropbox) to clip. NEVER include Profile Pics, Watermark/Logo folders, or Sample clips!")
    example_clip_urls: list[str] = Field(default_factory=list, description="Example/sample clip URLs shown as editing references.")
    brand_asset_urls: list[str] = Field(default_factory=list, description="ONLY video watermark / overlay logo URLs (Drive/Dropbox/PNG). NEVER include Profile Pics!")
    profile_pic_urls: list[str] = Field(default_factory=list, description="Channel profile picture / fan page avatar links (not videos or watermarks).")
    edit_rules: CampaignRules = Field(default_factory=CampaignRules)


class CampaignAuditResult(BaseModel):
    condition_grade: Literal["A", "B", "C", "REJECT"] = Field(
        description="A = great RPM (>= $1.25) + strong budget + YouTube allowed + clear assets/rules; B = passes all thresholds cleanly (e.g. $1.00-$1.24 RPM or minor missing info); C = borderline/missing numeric details; REJECT = fails RPM, remaining budget, or YouTube not allowed."
    )
    grade_reasoning: str = Field(
        default="",
        description="Clear 1-2 sentence explanation of WHY this exact grade (A, B, C, or REJECT) was given — and if B, C, or REJECT, explicitly state what held it back from Grade A or caused rejection.",
    )
    conditions_passed: bool = Field(
        description="True only if RPM >= $1.0, remaining budget >= $500, YouTube/Shorts is allowed, and min views are reasonable."
    )
    condition_notes: list[str] = Field(default_factory=list, description="Short bullet reasons for the condition grade.")
    account_red_flags: list[str] = Field(
        default_factory=list,
        description="High-priority RED FLAGS for new/growing accounts: minimum followers/subscribers (e.g. 500+), minimum account age (e.g. 30+ days), minimum prior posts (e.g. 10+), 'no newly created accounts', or strict ban triggers.",
    )
    editor_can_do: Literal["YES", "PARTIAL", "NO"] = Field(
        description="YES if our automated video editor handles all rules, PARTIAL if minor caveats, NO if impossible (e.g. requires UGC/webcam/voiceover)."
    )
    matched_requirements: list[str] = Field(default_factory=list, description="Campaign rules our automated editor handles.")
    unsupported_requirements: list[str] = Field(default_factory=list, description="Campaign rules our automated editor CANNOT do.")
    rule_verdicts: list[RuleVerdict] = Field(
        default_factory=list,
        description="Itemized rule-by-rule CAN / CHECK / CANNOT breakdown covering payout, account eligibility, video editing, @/# metadata, and submission — each with a clear WHY reason.",
    )
    auto_filled_data: AutoFilledCampaignData = Field(default_factory=AutoFilledCampaignData)


GOOGLE_DOC_ID_RE = re.compile(r"docs\.google\.com/document/d/([a-zA-Z0-9_-]+)")
GOOGLE_SHEET_ID_RE = re.compile(r"docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)")
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")


def _to_export_url(doc_url: str) -> str:
    match = GOOGLE_DOC_ID_RE.search(doc_url)
    if match:
        doc_id = match.group(1)
        return f"https://docs.google.com/document/d/{doc_id}/export?format=txt"
    return doc_url


def _unwrap_google_redirect(href: str) -> str:
    from urllib.parse import parse_qs, unquote, urlparse

    u = (href or "").strip()
    if "google.com/url?" in u.lower():
        try:
            qs = parse_qs(urlparse(u).query)
            if qs.get("q"):
                return unquote(qs["q"][0]).strip()
        except Exception:
            pass
    return u


def _shrink_image_bytes(raw_bytes: bytes, max_dim: int = 1024) -> tuple[bytes, str] | None:
    """Validate and resize an embedded doc image to a compact JPEG for Gemini Vision (skip tiny icons)."""
    try:
        import io
        from PIL import Image

        im = Image.open(io.BytesIO(raw_bytes))
        if im.width < 110 or im.height < 110:
            return None
        im = im.convert("RGB")
        if max(im.width, im.height) > max_dim:
            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        return None


async def fetch_doc_bundle(doc_url: str) -> dict[str, Any]:
    """
    Fetch a public Google Doc (/export?format=html preserving ALL hyperlinks & embedded images),
    Google Sheet (/export?format=csv), PDF brief, or fallback web URL.
    """
    import base64
    from bs4 import BeautifulSoup

    raw_url = doc_url.strip()
    match_doc = GOOGLE_DOC_ID_RE.search(raw_url)
    match_sheet = GOOGLE_SHEET_ID_RE.search(raw_url)
    is_gdoc = bool(match_doc)
    is_gsheet = bool(match_sheet)

    if match_doc:
        target_url = f"https://docs.google.com/document/d/{match_doc.group(1)}/export?format=html"
    elif match_sheet:
        target_url = f"https://docs.google.com/spreadsheets/d/{match_sheet.group(1)}/export?format=csv"
    else:
        target_url = raw_url

    async with httpx.AsyncClient(follow_redirects=True, timeout=35.0) as client:
        resp = await client.get(
            target_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ClipFactory/1.0"},
        )
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()

        # Handle PDF briefs cleanly (if pypdf or pymupdf is installed)
        if "application/pdf" in ctype or raw_url.lower().split("?")[0].endswith(".pdf"):
            pdf_text = ""
            pdf_imgs: list[dict[str, Any]] = []
            try:
                import io as _io
                import fitz  # PyMuPDF if available

                doc = fitz.open(stream=resp.content, filetype="pdf")
                parts = []
                for pg in doc[:12]:
                    parts.append(pg.get_text("text"))
                pdf_text = "\n".join(parts).strip()
            except Exception:
                try:
                    import io as _io
                    from pypdf import PdfReader

                    reader = PdfReader(_io.BytesIO(resp.content))
                    pdf_text = "\n".join((pg.extract_text() or "") for pg in reader.pages[:12]).strip()
                except Exception:
                    pdf_text = ""
            found_urls = URL_RE.findall(pdf_text)
            labeled = [{"label": u, "url": u.rstrip(".,;:"), "context": u} for u in dict.fromkeys(found_urls)]
            return {"text": pdf_text, "labeled_links": labeled, "images": pdf_imgs}

        body = resp.text

    # Handle Google Sheets CSV cleanly
    if is_gsheet or "text/csv" in ctype:
        import csv as _csv
        import io as _io

        rows_txt: list[str] = []
        labeled_links: list[dict[str, str]] = []
        seen_u: set[str] = set()
        for row in _csv.reader(_io.StringIO(body)):
            cells = [c.strip() for c in row if c.strip()]
            if not cells:
                continue
            row_line = " | ".join(cells)
            rows_txt.append(row_line)
            for u in URL_RE.findall(row_line):
                cu = u.rstrip(".,;:")
                if cu not in seen_u:
                    seen_u.add(cu)
                    labeled_links.append({"label": cells[0][:80], "url": cu, "context": row_line[:180]})
        return {"text": "\n".join(rows_txt)[:30000], "labeled_links": labeled_links, "images": []}

    if "<html" not in body[:1000].lower() and "<body" not in body[:2000].lower():
        return {"text": body.strip(), "labeled_links": [], "images": []}

    soup = BeautifulSoup(body, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()

    # 1. Extract embedded images BEFORE mutating DOM
    images: list[dict[str, Any]] = []
    for img in soup.find_all("img"):
        src = str(img.get("src") or "").strip()
        if not src:
            continue
        raw_b: bytes | None = None
        if src.startswith("data:image/") and ";base64," in src:
            try:
                raw_b = base64.b64decode(src.split(";base64,", 1)[1])
            except Exception:
                raw_b = None
        elif src.startswith(("http://", "https://")) and len(images) < 6:
            try:
                async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as ic:
                    ir = await ic.get(src, headers={"User-Agent": "Mozilla/5.0 ClipFactory/1.0"})
                    if ir.status_code == 200 and len(ir.content) > 4000:
                        raw_b = ir.content
            except Exception:
                raw_b = None
        if raw_b:
            shrunk = _shrink_image_bytes(raw_b)
            if shrunk:
                images.append({"bytes": shrunk[0], "mime_type": shrunk[1], "size": len(raw_b)})
    # Keep up to 4 largest reference images (skips decorative headers, preserves reference frames!)
    images.sort(key=lambda x: x["size"], reverse=True)
    images = images[:4]

    # 2. Extract every hyperlink with its label + surrounding context AND rewrite anchor text inline as "[Label](URL)"
    labeled_links: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = _unwrap_google_redirect(str(a["href"])).rstrip(".,;:")
        if not href.startswith(("http://", "https://")):
            continue
        label = a.get_text(" ", strip=True)
        parent_txt = a.parent.get_text(" ", strip=True)[:180] if a.parent else label
        if href not in seen_urls:
            seen_urls.add(href)
            labeled_links.append({"label": label or href, "url": href, "context": parent_txt})
        # Inline the actual URL right beside its label so Gemini ALWAYS sees which link belongs to which section!
        if label and href not in label:
            a.string = f"{label} ({href})"

    lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
    clean_text = "\n".join(lines)

    # Fallback if Google returned an auth gate or empty HTML
    if is_gdoc and len(clean_text) < 40:
        return {"text": "", "labeled_links": [], "images": []}

    return {"text": clean_text, "labeled_links": labeled_links, "images": images}


async def fetch_doc_text(doc_url: str) -> str:
    """Fetch text (with preserved inline hyperlinks) from a public Google Doc or web URL."""
    bundle = await fetch_doc_bundle(doc_url)
    return str(bundle.get("text") or "")


def _extract_urls_from_text(text: str) -> list[str]:
    urls = URL_RE.findall(text)
    seen: set[str] = set()
    cleaned: list[str] = []
    for url in urls:
        u = url.rstrip(".,;:")
        ul = u.lower()
        if any(host in ul for host in ("youtube.com", "youtu.be", "drive.google.com", "dropbox.com", "vimeo.com")) or re.search(
            r"\.(png|webp|jpg|jpeg|svg)(\?|$)", ul
        ):
            if u not in seen:
                seen.add(u)
                cleaned.append(u)
    return cleaned


META_DESC_PATTERNS = (
    "bio must",
    "your bio",
    "dedicated page",
    "fan page",
    "screen recording",
    "every clip must",
    "clips must",
    "post from a page",
    "personal or random",
    "support chat",
    "drop your edit",
    "audience required",
)


def sanitize_required_description_text(raw: str) -> str:
    """Prevent campaign meta-rules (like channel bio instructions) from being pasted into video descriptions."""
    txt = (raw or "").strip()
    if not txt:
        return ""
    low = txt.lower()
    if any(pat in low for pat in META_DESC_PATTERNS):
        return ""
    return txt


def _detect_logo_or_watermark_hints(
    text: str,
    urls: list[str],
    labeled_links: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Deterministic scanner for logo/watermark requirements, corner position, watermark URLs, and profile-pic URLs."""
    low = (text or "").lower()
    negated = bool(re.search(r"\b(no|without|don'?t\s+add|do\s+not\s+add|never\s+add)\s+(a\s+|any\s+)?(logo|watermark)s?\b", low))
    has_req = False
    if not negated:
        has_req = bool(
            re.search(
                r"\b(logo\s+on\s+screen|corner\s+logo|logo\s+in\s+(a\s+|the\s+)?corner|watermark|brand\s+assets?|logo\s+files?|include\s+(the\s+|our\s+)?logo|add\s+(the\s+|our\s+)?logo|overlay\s+(the\s+|our\s+)?logo|logo\s+overlay|must\s+(have|include|show|contain)\s+[^.\n]{0,40}\blogo\b)\b",
                low,
            )
        )

    pos = "top_right"
    if re.search(r"\b(top[\s-]*left|upper[\s-]*left)\b", low) and not re.search(r"\b(top[\s-]*right|upper[\s-]*right)\b", low):
        if "logo" in low or "watermark" in low:
            pos = "top_left"
    elif re.search(r"\b(bottom[\s-]*left|lower[\s-]*left)\b", low) and ("logo" in low or "watermark" in low):
        pos = "bottom_left"
    elif re.search(r"\b(bottom[\s-]*right|lower[\s-]*right)\b", low) and ("logo" in low or "watermark" in low):
        pos = "bottom_right"

    instruction_snippet = ""
    if has_req:
        for line in (text or "").splitlines():
            ll = line.strip().lower()
            if any(k in ll for k in ("watermark", "logo on screen", "corner", "logo")):
                if "profile pic" not in ll:
                    instruction_snippet = line.strip()[:220]
                    break

    watermark_urls: list[str] = []
    profile_pic_urls: list[str] = []

    video_link_re = re.compile(r"(?:youtu\.be/|youtube\.com/(?:watch|shorts|live)|vimeo\.com/|\.(?:mp4|mov|mkv|webm)(?:\?|$))", re.I)

    # 1. Highest precision: check labeled links from Google Doc HTML / Notion / Content Rewards Reference Materials
    for item in (labeled_links or []):
        u = str(item.get("url") or "").strip().rstrip(".,;:")
        if not u.startswith(("http://", "https://")) or video_link_re.search(u):
            continue
        lbl_ctx = f"{item.get('label', '')} {item.get('context', '')}".lower()
        if any(k in lbl_ctx for k in ("profile pic", "profile picture", "pfp", "avatar", "fan page pic")):
            if u not in profile_pic_urls:
                profile_pic_urls.append(u)
        elif any(k in lbl_ctx for k in ("watermark", "logo", "brand asset", "brand kit", "media kit", "overlay")):
            if u not in watermark_urls:
                watermark_urls.append(u)

    # 2. Fallback scan over raw URLs + surrounding text window
    for u in urls:
        if u in profile_pic_urls or u in watermark_urls or video_link_re.search(u):
            continue
        ul = u.lower()
        if re.search(r"\.(png|webp|svg)(\?|$)", ul):
            watermark_urls.append(u)
            continue
        idx = low.find(ul[:48])
        if idx != -1:
            window = low[max(0, idx - 120) : min(len(low), idx + len(u) + 80)]
            if any(k in window for k in ("profile pic", "profile picture", "pfp", "avatar")):
                profile_pic_urls.append(u)
            elif any(k in window for k in ("watermark", "logo", "brand asset", "brand kit", "media kit", "overlay")):
                watermark_urls.append(u)

    return {
        "requires_logo_or_watermark": has_req,
        "logo_position": pos,
        "logo_instructions": instruction_snippet,
        "brand_asset_urls": list(dict.fromkeys(watermark_urls)),
        "profile_pic_urls": list(dict.fromkeys(profile_pic_urls)),
    }


def _detect_account_eligibility_blockers(text: str) -> dict[str, Any]:
    """
    Deterministic detector for account blockers tailored to our current setup:
      - All accounts are BRAND NEW (< 100 followers) general clipping channels
      - We CANNOT post from creator-specific dedicated fan pages
    """
    low = (text or "").lower()
    dedicated_fan_page = bool(
        re.search(
            r"\b(dedicated\s+(?:fan\s+)?page|fan\s+page\s+dedicated|must\s+(?:be\s+)?(?:posted\s+from\s+)?a\s+fan\s+page|official\s+fan\s+page|page\s+dedicated\s+to|dedicated\s+to\s+this\s+(?:show|creator|podcast|brand)|personal\s+or\s+random[- ]niche\s+accounts?\s+(?:are\s+)?not\s+approved|create\s+(?:a\s+|your\s+)?fan\s+page|must\s+have\s+a\s+dedicated)\b",
            low,
        )
    )
    forbids_new = bool(
        re.search(
            r"\b(accounts?\s+made\s+for\s+this\s+campaign\s+(?:are\s+|will\s+be\s+)?rejected|no\s+new(?:ly\s+created)?\s+accounts?|brand[- ]new\s+accounts?\s+(?:are\s+)?not\s+(?:allowed|approved|eligible)|existing\s+accounts?\s+only)\b",
            low,
        )
    )
    min_followers = 0
    for m in re.finditer(r"(?:at\s+least|minimum(?:\s+of)?|min\.?|>=?|require[sd]?)\s*([0-9][0-9,]*)\s*(k)?\s*\+?\s*(?:followers|subscribers|subs)\b", low):
        val = int(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
        min_followers = max(min_followers, val)
    if min_followers == 0:
        for m in re.finditer(r"\b([0-9][0-9,]*)\s*(k)?\s*\+\s*(?:followers|subscribers|subs)\b", low):
            val = int(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
            min_followers = max(min_followers, val)

    min_age_days = 0
    for m in re.finditer(r"(?:at\s+least|minimum(?:\s+of)?|min\.?|>=?)\s*(\d+)\s*(days?|weeks?|months?)\s*old\b", low):
        n = int(m.group(1))
        unit = m.group(2)
        days = n * 30 if unit.startswith("month") else n * 7 if unit.startswith("week") else n
        min_age_days = max(min_age_days, days)

    min_posts = 0
    for m in re.finditer(r"(?:at\s+least|minimum(?:\s+of)?|min\.?|>=?)\s*(\d+)\s*(?:prior\s+|existing\s+)?(?:posts|videos|uploads)\b", low):
        min_posts = max(min_posts, int(m.group(1)))

    return {
        "requires_dedicated_fan_page": dedicated_fan_page,
        "forbids_new_accounts": forbids_new,
        "min_followers_required": min_followers,
        "min_account_age_days": min_age_days,
        "min_existing_posts_required": min_posts,
    }


def _detect_tag_mention_restrictions(text: str) -> dict[str, Any]:
    """Deterministic detector for strict #hashtag and @mention allow/forbid rules."""
    low = (text or "").lower()
    forbid_hashtags = bool(
        re.search(
            r"\b(no\s+hashtags?|do\s+not\s+(?:use|add|include)\s+(?:any\s+)?hashtags?|don'?t\s+(?:use|add|include)\s+(?:any\s+)?hashtags?|zero\s+hashtags?|without\s+(?:any\s+)?hashtags?|never\s+use\s+hashtags?)\b",
            low,
        )
    )
    strict_hashtags_only = bool(
        re.search(
            r"\b(only\s+use\s+(?:these|the\s+following)\s+hashtags?|no\s+extra\s+hashtags?|do\s+not\s+add\s+extra\s+hashtags?|don'?t\s+add\s+other\s+hashtags?)\b",
            low,
        )
    )
    forbid_mentions = bool(
        re.search(
            r"\b(no\s+@?mentions?|do\s+not\s+(?:tag|mention)\s+(?:us|the\s+creator|the\s+brand|anyone|any\s+account)|don'?t\s+(?:tag|mention)\s+(?:us|the\s+creator|the\s+brand|anyone)|never\s+tag\s+(?:us|@)|no\s+tagging)\b",
            low,
        )
    )
    forbidden_hashtags: list[str] = []
    for m in re.finditer(r"(?:do\s+not|don'?t|never|avoid|no)\b[^.\n]{0,40}(#[a-z0-9_]+)", low):
        if m.group(1) not in forbidden_hashtags:
            forbidden_hashtags.append(m.group(1))
    forbidden_mentions: list[str] = []
    for m in re.finditer(r"(?:do\s+not|don'?t|never|avoid|no)\b[^.\n]{0,40}(@[a-z0-9_.-]+)", low):
        handle = m.group(1).rstrip(".,;:!?")
        if handle and handle not in forbidden_mentions:
            forbidden_mentions.append(handle)

    return {
        "forbid_hashtags": forbid_hashtags,
        "strict_hashtags_only": strict_hashtags_only,
        "forbid_mentions": forbid_mentions,
        "forbidden_hashtags": forbidden_hashtags,
        "forbidden_mentions": forbidden_mentions,
    }


def _detect_extra_operational_flags(text: str) -> list[str]:
    """Catch critical operational/account requirements like Dedicated Fan Page, Analytics Screen Recording, and Tier-1 %."""
    low = (text or "").lower()
    flags: list[str] = []
    if _detect_account_eligibility_blockers(text)["requires_dedicated_fan_page"]:
        flags.append("CANNOT DO — Dedicated Fan Page Required: Clips must be posted from a fan page dedicated to this creator/show (general/personal accounts are rejected).")
    if _detect_account_eligibility_blockers(text)["forbids_new_accounts"]:
        flags.append("CANNOT DO — New Accounts Rejected: Brand-new accounts / accounts made for this campaign are not approved.")
    if any(k in low for k in ("screen recording", "analytics screen", "submit a screen recording")):
        flags.append("Manual Analytics Screen Recording Required: Must submit a screen recording of clip analytics in support chat to get approved/paid.")
    m_t1 = re.search(r"(\d{2,3})\s*%\s*(?:of[^.\n]{0,40})?tier\s*1", low)
    if m_t1:
        flags.append(f"Audience Gate: At least {m_t1.group(1)}% Tier-1 audience (US, UK, Canada, Australia) required for payout.")
    if "drop your edit in the support chat" in low or "review before you post" in low:
        flags.append("Pre-Post Review Note: Brief recommends dropping edits in support chat for review before posting.")
    return flags


def parse_rules_with_gemini(
    raw_text: str,
    *,
    labeled_links: list[dict[str, str]] | None = None,
    doc_images: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Use Gemini Structured JSON Output (+ Vision on embedded reference images) to extract strict campaign rules."""
    extracted_urls = _extract_urls_from_text(raw_text)
    if labeled_links:
        for item in labeled_links:
            u = str(item.get("url") or "").strip()
            if u and u not in extracted_urls:
                extracted_urls.append(u)

    if not settings.gemini_api_key:
        fallback = CampaignRules(
            campaign_summary="Parsed locally (GEMINI_API_KEY not set).",
            source_media_urls=extracted_urls,
        )
        return fallback.model_dump()

    links_block = ""
    if labeled_links:
        links_block = "\nLABELED LINKS EXTRACTED FROM DOCUMENT:\n" + "\n".join(
            f"- [{item.get('label', '')}] -> {item.get('url', '')} (context: {item.get('context', '')[:120]})"
            for item in labeled_links[:30]
        )

    prompt = (
        "You are a strict compliance parser for Content Rewards clipping campaigns.\n"
        "Read ALL document text, ALL labeled hyperlinks, AND any attached reference screenshots/images.\n"
        "Extract EVERY rule into the exact JSON schema:\n"
        "- Separate links strictly by their label/purpose:\n"
        "  * `source_media_urls`: ONLY raw long-form video footage to clip (NEVER Profile Pics, Watermarks, Logos, or Sample clips).\n"
        "  * `brand_asset_urls`: ONLY video watermark / overlay logo links (e.g. 'Watermark folder', 'Logo files'). NEVER Profile Pics!\n"
        "  * `profile_pic_urls`: Channel/fan-page profile pictures or avatars.\n"
        "  * `example_clip_urls`: Sample/example reference clips.\n"
        "- Fill `required_mentions_by_platform` cleanly per platform (e.g. {'youtube': ['@TwinDoctorsTV'], 'tiktok': ['@the_twin_doctors'], 'instagram': ['@thetwindoctors_']}).\n"
        "- Fill `required_description_text` ONLY with literal text/URLs/disclosures that must be pasted verbatim into every VIDEO description (NEVER channel bio instructions or setup rules!).\n"
        "- If reference screenshots are attached, describe exact visual rules (watermark corner/size, framing/black bars, caption look, clean vs overlays) in `doc_visual_notes`.\n"
        "- Capture ALL account/submission red flags (followers, account age, prior posts, dedicated fan page, analytics screen recording, Tier-1 %).\n\n"
        f"{links_block}\n\n"
        f"DOCUMENT TEXT:\n{raw_text[:45000]}"
    )

    contents: Any = prompt
    if doc_images:
        parts: list[Any] = [prompt]
        for img in doc_images[:4]:
            if img.get("bytes"):
                parts.append(types.Part.from_bytes(data=img["bytes"], mime_type=str(img.get("mime_type") or "image/jpeg")))
        if len(parts) > 1:
            contents = parts

    response = generate_content_with_fallback(
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CampaignRules,
            temperature=0.1,
        ),
    )

    parsed = CampaignRules.model_validate_json(response.text)
    parsed.required_description_text = sanitize_required_description_text(parsed.required_description_text)

    logo_hints = _detect_logo_or_watermark_hints(raw_text, extracted_urls, labeled_links=labeled_links)
    parsed.brand_asset_urls = list(dict.fromkeys([*parsed.brand_asset_urls, *logo_hints["brand_asset_urls"]]))
    parsed.profile_pic_urls = list(dict.fromkeys([*parsed.profile_pic_urls, *logo_hints["profile_pic_urls"]]))
    # Never leave profile-pic or watermark folders inside source_media_urls
    non_video_urls = set(parsed.brand_asset_urls) | set(parsed.profile_pic_urls) | set(parsed.example_clip_urls)
    parsed.source_media_urls = [u for u in dict.fromkeys(parsed.source_media_urls) if u not in non_video_urls]
    if logo_hints["requires_logo_or_watermark"] and not parsed.requires_logo_or_watermark:
        parsed.requires_logo_or_watermark = True
    if not parsed.logo_instructions and logo_hints["logo_instructions"]:
        parsed.logo_instructions = logo_hints["logo_instructions"]
    det_tags = _detect_tag_mention_restrictions(raw_text)
    if det_tags["forbid_hashtags"]:
        parsed.forbid_hashtags = True
        parsed.required_hashtags = []
    if det_tags["strict_hashtags_only"]:
        parsed.strict_hashtags_only = True
    if det_tags["forbid_mentions"]:
        parsed.forbid_mentions = True
        parsed.required_mentions = []
        parsed.required_mentions_by_platform = PlatformMentions()
    parsed.forbidden_hashtags = list(dict.fromkeys([*parsed.forbidden_hashtags, *det_tags["forbidden_hashtags"]]))
    parsed.forbidden_mentions = list(dict.fromkeys([*parsed.forbidden_mentions, *det_tags["forbidden_mentions"]]))

    det_b = _detect_account_eligibility_blockers(raw_text)
    if det_b["requires_dedicated_fan_page"]:
        parsed.requires_dedicated_fan_page = True
    if det_b["forbids_new_accounts"]:
        parsed.forbids_new_accounts = True
    parsed.min_followers_required = max(parsed.min_followers_required, det_b["min_followers_required"])
    parsed.min_account_age_days = max(parsed.min_account_age_days, det_b["min_account_age_days"])
    parsed.min_existing_posts_required = max(parsed.min_existing_posts_required, det_b["min_existing_posts_required"])
    extra_flags = _detect_extra_operational_flags(raw_text)
    parsed.account_red_flags = list(dict.fromkeys([*parsed.account_red_flags, *extra_flags]))
    return parsed.model_dump()


async def parse_campaign_doc(doc_url: str) -> dict[str, Any]:
    """Fetch a Google Doc (HTML + hyperlinks + embedded reference images) or raw rules text and parse with Gemini."""
    if doc_url.strip().startswith(("http://", "https://")):
        bundle = await fetch_doc_bundle(doc_url)
        return parse_rules_with_gemini(
            str(bundle.get("text") or ""),
            labeled_links=bundle.get("labeled_links") or [],
            doc_images=bundle.get("images") or [],
        )
    return parse_rules_with_gemini(doc_url)


def _normalize_canonical_platforms(raw_list: list[str]) -> list[str]:
    canonical: list[str] = []
    for item in raw_list or []:
        s = str(item or "").strip().lower()
        name: str | None = None
        if "youtube" in s or "yt" in s or "shorts" in s:
            name = "YouTube"
        elif "tiktok" in s or "tik tok" in s:
            name = "TikTok"
        elif "instagram" in s or s in ("ig", "reels", "ig reels"):
            name = "Instagram"
        elif "facebook" in s or s in ("fb", "fb reels"):
            name = "Facebook"
        elif s in ("x", "twitter", "x/twitter", "x (twitter)") or "twitter" in s:
            name = "X"
        if name and name not in canonical:
            canonical.append(name)
    return canonical


def audit_campaign_with_gemini(
    scraped: dict[str, Any],
    doc_text: str = "",
) -> dict[str, Any]:
    """
    Run Gemini Dual Audit (Condition Grade + Video Editor Capability Check) on scraped
    Content Rewards campaign text + optional fetched Google Doc rules text.
    """
    platform_url = str(scraped.get("platform_url") or "")
    rules_doc_url = str(scraped.get("rules_doc_url") or "")
    scraped_footage = list(scraped.get("source_media_urls") or [])
    labeled_links: list[dict[str, str]] = list(scraped.get("labeled_links") or [])
    doc_images: list[dict[str, Any]] = list(scraped.get("doc_images") or [])
    doc_footage = _extract_urls_from_text(doc_text) if doc_text else []
    labeled_urls = [str(x.get("url") or "").strip() for x in labeled_links if x.get("url")]
    merged_footage = list(dict.fromkeys([*scraped_footage, *doc_footage, *labeled_urls]))
    hints = scraped.get("hints") or {}

    scraped_platforms = _normalize_canonical_platforms(list(scraped.get("allowed_platforms") or []))
    scraped_payouts: dict[str, dict[str, float]] = dict(scraped.get("platform_payouts") or {})
    scraped_yt_rpm = float(scraped.get("youtube_rpm_usd") or 0.0)
    scraped_yt_min_payout = float(scraped.get("youtube_min_payout_usd") or 0.0)

    if not settings.gemini_api_key:
        fallback = CampaignAuditResult(
            condition_grade="C",
            conditions_passed=False,
            condition_notes=["GEMINI_API_KEY is not configured in .env; cannot run Gemini Dual Audit."],
            editor_can_do="PARTIAL",
            matched_requirements=["9:16 vertical crop", "Animated .ass captions"],
            unsupported_requirements=["Gemini API key missing for full capability audit"],
            auto_filled_data=AutoFilledCampaignData(
                name=str(hints.get("name") or scraped.get("page_title") or "Untitled Campaign"),
                creator_name=str(hints.get("creator_name") or ""),
                platform_url=platform_url,
                rules_doc_url=rules_doc_url,
                rpm_usd=float(hints.get("rpm_usd") or 0.0),
                total_budget_usd=float(hints.get("total_budget_usd") or 0.0),
                remaining_budget_usd=float(hints.get("remaining_budget_usd") or 0.0),
                remaining_budget_pct=float(hints.get("remaining_budget_pct") or 0.0),
                supported_platforms=list(hints.get("platforms") or ["youtube_shorts"]),
                source_media_urls=merged_footage,
            ),
        )
        return fallback.model_dump()

    can_do_bullets = "\n".join(f"- {item}" for item in EDITOR_CAPABILITIES["can_do"])
    cannot_do_bullets = "\n".join(f"- {item}" for item in EDITOR_CAPABILITIES["cannot_do"])
    my_prof = load_account_profile()
    my_max_foll = int(my_prof.get("max_followers", 99))
    my_age_days = int(my_prof.get("account_age_days", 7))
    my_posts = int(my_prof.get("existing_posts", 3))
    my_fan_page_ok = bool(my_prof.get("allow_dedicated_fan_page", False))

    prompt = f"""You are a strict Content Rewards Campaign Auditor for an automated YouTube Shorts & TikTok clipping pipeline.
Perform a thorough audit and return ONLY valid JSON matching the schema:

### USER'S LIVE ACCOUNT PROFILE (COMPARE EVERY ACCOUNT RULE AGAINST THIS!)
- Current max followers/subscribers: {my_max_foll}
- Current account age: ~{my_age_days} days
- Existing prior posts: ~{my_posts}
- Dedicated creator fan pages available: {'YES' if my_fan_page_ok else 'NO (general clipping accounts only)'}

### AUDIT 1: CONDITION GRADE (`condition_grade`, `conditions_passed`, `condition_notes`)
Evaluate profitability and eligibility using these hard rules:
- Minimum RPM: >= ${settings.min_rpm_usd:.2f} per 1,000 views
- Minimum Remaining Budget: >= ${settings.min_budget_remaining_usd:.0f} (and ideally >= {settings.min_budget_remaining_pct:.0f}% remaining)
  IMPORTANT: On Content Rewards, the Budget widget displays "$SPENT / $TOTAL" followed by "$REMAINING still up for grabs". Always extract the REMAINING amount (e.g. "$4,707 still up for grabs", or TOTAL - SPENT) as `remaining_budget_usd` — NEVER the spent amount!
- Platform Eligibility (SOURCE OF TRUTH): Clip Factory supports BOTH **YouTube Shorts** AND **TikTok**! The live Content Rewards platform payout cards (`SCRAPED ALLOWED PLATFORMS` below) are the authoritative source of truth. If "YouTube" OR "TikTok" appears in `SCRAPED ALLOWED PLATFORMS`, the campaign IS platform-eligible! Only reject for platform eligibility if NEITHER YouTube NOR TikTok is allowed (e.g. Instagram-only or X-only).
- ITEMIZED RULE VERDICTS (`rule_verdicts`): Emit 5 to 12 concise rows covering every concrete requirement in the brief (payout/RPM, platforms, followers/age/fan-page gates, watermark/logo, framing/black bars, captions, @/# rules, B-roll/music, submission/analytics recording). For EACH row set `status` = `CAN` (automated 100%), `CHECK` (partial/manual verification needed), or `CANNOT` (blocker we cannot satisfy), with a direct 1-sentence `reason` explaining WHY!
- STRUCTURED VISUAL BLUEPRINT (`edit_rules.doc_visual_style`): Inspect any attached brief reference images & text rules and populate `framing_mode` (`vertical_9_16`, `split_screen`, `square_black_bars`, `widescreen_black_bars`), `caption_preset` (`hormozi_pop`, `submagic_pill`, `clean_podcast`, `editorial_minimal`), `caption_position`, `caption_color_hex`, `uses_top_hook_box`, and `visual_summary`.
- SILENCE CUTS (`edit_rules.allow_silence_cuts`): True by default; set False ONLY if rules forbid cutting pauses or editing speaker cadence.
- Minimum views per clip for payout should be reasonable (e.g., <= 50,000 views, or 0 if not stated).
- ACCOUNT ELIGIBILITY RED FLAGS (CRITICAL — OUR CURRENT ACCOUNTS ARE ALL BRAND-NEW GENERAL CLIPPING CHANNELS WITH UNDER 100 FOLLOWERS!):
  Carefully scan the campaign page, Notion, and Google Doc for ANY account blocker we CANNOT currently meet:
  * Dedicated Fan Page / Creator-Specific Page required (e.g. "must be a fan page dedicated to this show/creator", "personal or random-niche accounts are not approved", "official fan page bio required") -> set `edit_rules.requires_dedicated_fan_page = true`
  * Minimum followers/subscribers required (e.g. "100 followers", "500 followers", "1,000 subscribers") -> extract `edit_rules.min_followers_required` (WE ONLY HAVE <100 FOLLOWERS RIGHT NOW!)
  * Minimum account age (e.g. "at least 14/30 days old") -> extract `edit_rules.min_account_age_days`
  * New accounts rejected (e.g. "accounts made for this campaign are rejected", "no newly created accounts") -> set `edit_rules.forbids_new_accounts = true`
  * Minimum existing posts required (e.g. "at least 10 posts before first clip") -> extract `edit_rules.min_existing_posts_required`
  * Strict ban/rejection rules (e.g. "never message creator", "keep post up 30 days", "analytics screen recording required")
  Put EVERY detected account gate or ban risk into `account_red_flags` AND `edit_rules.account_red_flags`!
  IMPORTANT: If `requires_dedicated_fan_page` is true OR `forbids_new_accounts` is true OR `min_followers_required >= 50` OR `min_account_age_days >= 7` OR `min_existing_posts_required >= 3`, treat this as a HARD BLOCKER we CANNOT DO right now: set `conditions_passed = false`, set `condition_grade = "REJECT"`, add the exact blocker to `condition_notes`, and highlight it clearly in `grade_reasoning`!
- Grade A = strong RPM (>= $1.25/1k) + strong remaining budget + YouTube or TikTok allowed + clear rules/footage + NO account/fan-page/follower/new-account blockers; B = passes all thresholds cleanly (e.g. RPM at $1.00-$1.24 floor or minor missing details); C = borderline/missing numeric details; REJECT = fails RPM, remaining budget, neither YouTube nor TikTok allowed, OR has blocking account-eligibility red flags (dedicated fan page required, 50+/100+ followers, new accounts rejected, account age/posts gate).
- ALWAYS fill `grade_reasoning` with a clear, direct 1-2 sentence explanation of WHY this exact grade (A, B, C, or REJECT) was assigned and what (if anything) held it back from Grade A.

### AUDIT 2: VIDEO EDITOR CAPABILITY CHECK (`editor_can_do`, `matched_requirements`, `unsupported_requirements`)
Compare EVERY campaign rule against our automated video editor's exact capabilities:

OUR VIDEO EDITOR CAN AUTOMATICALLY DO:
{can_do_bullets}

OUR VIDEO EDITOR CANNOT AUTOMATICALLY DO:
{cannot_do_bullets}

- Set `editor_can_do` = "YES" if our automated editor handles all required editing/formatting rules.
- Set `editor_can_do` = "PARTIAL" if core clipping works automatically but a minor manual tweak/check is needed.
- Set `editor_can_do` = "NO" if the campaign requires anything in CANNOT DO (e.g. filming original UGC, webcam facecam reaction, human voiceover, external mobile app filters, or complex 3D/After Effects).

### AUTO-FILLED DATA (`auto_filled_data`)
Extract exact Campaign Name, Creator/Brand, RPM ($/1k), YouTube-specific RPM & Min Payout (if YouTube is allowed), Total Budget ($), Remaining Budget ($) (use "$X still up for grabs" / remaining, NOT spent!), Remaining Budget %, Min Views for Payout, `allowed_platforms` (ONLY canonical names: "YouTube", "TikTok", "Instagram", "X", "Facebook"), Google Doc/Notion Rules URL, and classify EVERY link strictly using the `LABELED LINKS` list below:
- `source_media_urls`: ONLY raw long-form video footage to clip (e.g. YouTube episodes, Dropbox raw footage, "Source footage folder"). NEVER include "Profile Pics", "Watermark folder", "Logo", or "Example/Sample clips"!
- `brand_asset_urls`: ONLY video watermark / overlay logo links (e.g. "Watermark folder", "Logo files", "Brand Assets"). NEVER put "Profile Pics" here!
- `profile_pic_urls`: Channel / fan page profile pictures or avatars (e.g. "Profile Pics").
- `example_clip_urls`: Example/sample reference clips.
- `edit_rules.required_mentions_by_platform`: Map each platform to ONLY its own tag(s), e.g. `{{"youtube": ["@TwinDoctorsTV"], "tiktok": ["@the_twin_doctors"], "instagram": ["@thetwindoctors_"]}}`.
- STRICT `@` AND `#` COMPLIANCE:
  * If rules say **NO hashtags / do not use hashtags**, set `edit_rules.forbid_hashtags = true` and `required_hashtags = []`.
  * If rules say **ONLY use these exact hashtags / no extra hashtags**, set `edit_rules.strict_hashtags_only = true`.
  * If rules forbid specific `#tags`, put them in `edit_rules.forbidden_hashtags`.
  * If rules say **NO @mentions / do not tag us / never tag @creator**, set `edit_rules.forbid_mentions = true` and leave `required_mentions` empty.
  * If rules forbid specific `@handles`, put them in `edit_rules.forbidden_mentions`.
- `edit_rules.required_description_text`: ONLY literal text/URL/disclosure to paste verbatim into every VIDEO description (e.g. full episode link or #ad). NEVER put channel bio rules or account setup rules here — leave empty if none!
- `edit_rules.doc_visual_notes`: If embedded reference images from the brief are attached, inspect them carefully and note exact watermark corner/size, caption look/position, framing (e.g. black bars vs full 9:16, no blurred bg), and whether there is a top hook banner or clean video.
- `edit_rules.no_clickbait`: Set True if rules forbid clickbait text or twisting speaker quotes.
- `edit_rules.forbid_blurred_bg`: Set True if rules forbid blurred backgrounds.
- Also capture dedicated fan page rules, manual analytics screen recording rules, and Tier-1 % requirements inside `account_red_flags`.

CAMPAIGN URL: {platform_url}
PAGE TITLE: {scraped.get('page_title', '')}
SCRAPED ALLOWED PLATFORMS (from payout cards & top bar icons): {scraped_platforms}
SCRAPED PER-PLATFORM PAYOUT CARDS: {scraped_payouts}
DETECTED GOOGLE DOC URL: {rules_doc_url}
ATTACHED DOC REFERENCE IMAGES COUNT: {len(doc_images)}

--- ALL LABELED LINKS (FROM CAMPAIGN PAGE, GOOGLE DOC & NOTION) ---
{chr(10).join(f"- [{x.get('label', '')}] -> {x.get('url', '')} | {x.get('context', '')[:100]}" for x in labeled_links[:35]) if labeled_links else str(merged_footage)}

--- SCRAPED CAMPAIGN PAGE TEXT ---
{str(scraped.get('raw_text') or '')[:26000]}

--- LINKED GOOGLE DOC / NOTION RULES TEXT (WITH INLINE HYPERLINKS) ---
{doc_text[:24000] if doc_text else '(No linked Google Doc found)'}
"""

    contents: Any = prompt
    if doc_images:
        parts: list[Any] = [prompt]
        for img in doc_images[:4]:
            if img.get("bytes"):
                parts.append(types.Part.from_bytes(data=img["bytes"], mime_type=str(img.get("mime_type") or "image/jpeg")))
        if len(parts) > 1:
            contents = parts

    response = generate_content_with_fallback(
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CampaignAuditResult,
            temperature=0.1,
        ),
    )

    audit = CampaignAuditResult.model_validate_json(response.text)

    # Ensure URLs and calculated remaining_budget_pct are preserved cleanly
    afd = audit.auto_filled_data
    if not afd.platform_url:
        afd.platform_url = platform_url
    if not afd.rules_doc_url and rules_doc_url:
        afd.rules_doc_url = rules_doc_url

    # Sanitize required_description_text so channel bio / setup meta-instructions are NEVER pasted into video descriptions
    afd.edit_rules.required_description_text = sanitize_required_description_text(afd.edit_rules.required_description_text)

    # Keep example/sample clip URLs, brand watermark URLs, and profile-pic URLs strictly separated from raw source_media_urls
    example_urls = list(dict.fromkeys([*afd.example_clip_urls, *afd.edit_rules.example_clip_urls]))
    afd.example_clip_urls = example_urls
    afd.edit_rules.example_clip_urls = example_urls

    combined_rules_text = f"{str(scraped.get('raw_text') or '')}\n\n{doc_text or ''}"
    logo_hints = _detect_logo_or_watermark_hints(combined_rules_text, merged_footage, labeled_links=labeled_links)
    profile_urls = list(dict.fromkeys([*afd.profile_pic_urls, *afd.edit_rules.profile_pic_urls, *logo_hints["profile_pic_urls"]]))
    afd.profile_pic_urls = profile_urls
    afd.edit_rules.profile_pic_urls = profile_urls

    brand_urls = [
        u for u in dict.fromkeys([*afd.brand_asset_urls, *afd.edit_rules.brand_asset_urls, *logo_hints["brand_asset_urls"]])
        if u not in profile_urls
    ]
    afd.brand_asset_urls = brand_urls
    afd.edit_rules.brand_asset_urls = brand_urls

    if logo_hints["requires_logo_or_watermark"] and not afd.edit_rules.requires_logo_or_watermark:
        afd.edit_rules.requires_logo_or_watermark = True
    if not afd.edit_rules.logo_instructions and logo_hints["logo_instructions"]:
        afd.edit_rules.logo_instructions = logo_hints["logo_instructions"]
    if afd.edit_rules.logo_position == "top_right" and logo_hints["logo_position"] != "top_right":
        afd.edit_rules.logo_position = logo_hints["logo_position"]

    # Deterministic check for no_clickbait, forbid_blurred_bg, and strict #hashtag / @mention bans
    low_all = combined_rules_text.lower()
    if any(k in low_all for k in ("clickbait", "twist what", "misleading", "never cut or edit")):
        afd.edit_rules.no_clickbait = True
    if any(k in low_all for k in ("blurred background", "black background only", "plain black")):
        afd.edit_rules.forbid_blurred_bg = True
    det_tags = _detect_tag_mention_restrictions(combined_rules_text)
    if det_tags["forbid_hashtags"]:
        afd.edit_rules.forbid_hashtags = True
        afd.edit_rules.required_hashtags = []
    if det_tags["strict_hashtags_only"]:
        afd.edit_rules.strict_hashtags_only = True
    if det_tags["forbid_mentions"]:
        afd.edit_rules.forbid_mentions = True
        afd.edit_rules.required_mentions = []
        afd.edit_rules.required_mentions_by_platform = PlatformMentions()
    afd.edit_rules.forbidden_hashtags = list(dict.fromkeys([*afd.edit_rules.forbidden_hashtags, *det_tags["forbidden_hashtags"]]))
    afd.edit_rules.forbidden_mentions = list(dict.fromkeys([*afd.edit_rules.forbidden_mentions, *det_tags["forbidden_mentions"]]))

    # Prefer Gemini's filtered raw source videos (strictly excluding examples, watermarks, profile pics, & direct images)
    direct_img_re = re.compile(r"\.(png|webp|jpg|jpeg|svg)(\?|$)", re.I)
    non_video_set = set(example_urls) | set(brand_urls) | set(profile_urls)
    social_profile_re = re.compile(r"(?:instagram\.com|tiktok\.com/@|youtube\.com/@|docs\.google\.com/document)", re.I)
    gemini_media = [
        u for u in dict.fromkeys([*afd.source_media_urls, *afd.edit_rules.source_media_urls])
        if u not in non_video_set and not direct_img_re.search(u) and not social_profile_re.search(u)
    ]
    all_media = gemini_media if gemini_media else [
        u for u in merged_footage
        if u not in non_video_set and not direct_img_re.search(u) and not social_profile_re.search(u)
    ]
    afd.source_media_urls = all_media
    afd.edit_rules.source_media_urls = all_media

    if afd.edit_rules.submission_window_minutes <= 0:
        afd.edit_rules.submission_window_minutes = settings.cr_submit_deadline_minutes
    if afd.edit_rules.min_clip_seconds <= 0:
        afd.edit_rules.min_clip_seconds = 15
    if afd.edit_rules.max_clip_seconds <= 0:
        afd.edit_rules.max_clip_seconds = 58
    # Preserve verbatim brief/Notion/Doc text inside rules_json so ai_planner always sees exact title/caption/hashtag rules
    if not afd.edit_rules.raw_rules_excerpt:
        combined_src_rules = "\n\n".join(
            part for part in [doc_text[:2000].strip(), str(scraped.get("raw_text") or "")[:1200].strip()] if part
        )
        afd.edit_rules.raw_rules_excerpt = combined_src_rules[:2600]

    if afd.total_budget_usd > 0 and afd.remaining_budget_usd > 0:
        afd.remaining_budget_pct = round((afd.remaining_budget_usd / afd.total_budget_usd) * 100.0, 1)

    # Hard Account-Eligibility Red Flag Gate driven dynamically by the user's live Account Profile
    det_blockers = _detect_account_eligibility_blockers(combined_rules_text)
    if det_blockers["requires_dedicated_fan_page"]:
        afd.edit_rules.requires_dedicated_fan_page = True
    if det_blockers["forbids_new_accounts"]:
        afd.edit_rules.forbids_new_accounts = True
    if det_blockers["min_followers_required"] > afd.edit_rules.min_followers_required:
        afd.edit_rules.min_followers_required = det_blockers["min_followers_required"]
    if det_blockers["min_account_age_days"] > afd.edit_rules.min_account_age_days:
        afd.edit_rules.min_account_age_days = det_blockers["min_account_age_days"]
    if det_blockers["min_existing_posts_required"] > afd.edit_rules.min_existing_posts_required:
        afd.edit_rules.min_existing_posts_required = det_blockers["min_existing_posts_required"]

    # Check if brief forbids cutting speaker cadence/pauses
    if any(k in low_all for k in ("never cut", "do not cut", "unedited", "raw clip only", "don't cut")):
        afd.edit_rules.allow_silence_cuts = False

    # Check framing hints from brief text/images (e.g. 1:1 square with plain black bars)
    if afd.edit_rules.forbid_blurred_bg and ("1:1" in low_all or "square" in low_all):
        if afd.edit_rules.doc_visual_style.framing_mode == "vertical_9_16":
            afd.edit_rules.doc_visual_style.framing_mode = "square_black_bars"

    extra_op_flags = _detect_extra_operational_flags(combined_rules_text)
    merged_flags = list(dict.fromkeys([*(audit.account_red_flags or []), *(afd.edit_rules.account_red_flags or []), *extra_op_flags]))
    blocker_fan_page = afd.edit_rules.requires_dedicated_fan_page and (not my_fan_page_ok)
    blocker_followers = afd.edit_rules.min_followers_required > my_max_foll
    blocker_age = afd.edit_rules.min_account_age_days > my_age_days
    blocker_posts = afd.edit_rules.min_existing_posts_required > my_posts
    blocker_new_acc = afd.edit_rules.forbids_new_accounts and (my_age_days < 30)

    if blocker_fan_page:
        fp_txt = "CANNOT DO — Dedicated Fan Page Required (your Account Profile is set to general clipping pages only)."
        if not any("dedicated" in f.lower() and "fan page" in f.lower() for f in merged_flags):
            merged_flags.insert(0, fp_txt)
    if blocker_followers:
        flag_txt = f"CANNOT DO — Requires {afd.edit_rules.min_followers_required}+ followers/subscribers (your Account Profile max is {my_max_foll})."
        if not any(str(afd.edit_rules.min_followers_required) in f and "cannot do" in f.lower() for f in merged_flags):
            merged_flags.insert(0, flag_txt)
    if blocker_new_acc:
        na_txt = f"CANNOT DO — New Accounts Rejected (your Account Profile age is ~{my_age_days} days)."
        if not any("new accounts" in f.lower() for f in merged_flags):
            merged_flags.insert(0, na_txt)
    if blocker_age:
        flag_txt = f"CANNOT DO — Requires account age >= {afd.edit_rules.min_account_age_days} days (your profile is ~{my_age_days} days)."
        if not any(str(afd.edit_rules.min_account_age_days) in f for f in merged_flags):
            merged_flags.append(flag_txt)
    if blocker_posts:
        flag_txt = f"CANNOT DO — Requires >= {afd.edit_rules.min_existing_posts_required} existing posts (your profile has ~{my_posts})."
        if not any(str(afd.edit_rules.min_existing_posts_required) in f for f in merged_flags):
            merged_flags.append(flag_txt)
    audit.account_red_flags = merged_flags
    afd.edit_rules.account_red_flags = merged_flags

    if blocker_fan_page or blocker_new_acc or blocker_followers or blocker_age or blocker_posts:
        audit.conditions_passed = False
        audit.condition_grade = "REJECT"
        summary_bits = []
        if blocker_fan_page:
            summary_bits.append("Dedicated Fan Page required (we cannot do this)")
        if blocker_followers:
            summary_bits.append(f"{afd.edit_rules.min_followers_required}+ followers (profile has {my_max_foll})")
        if blocker_new_acc:
            summary_bits.append("no new accounts allowed")
        if blocker_age:
            summary_bits.append(f"{afd.edit_rules.min_account_age_days}+ days account age")
        if blocker_posts:
            summary_bits.append(f"{afd.edit_rules.min_existing_posts_required}+ prior posts")
        gate_reason = f"RED FLAG (CANNOT DO): {', '.join(summary_bits)}."
        if gate_reason not in audit.condition_notes:
            audit.condition_notes.insert(0, gate_reason)
        audit.grade_reasoning = f"{gate_reason} {audit.grade_reasoning}".strip() if gate_reason not in (audit.grade_reasoning or "") else audit.grade_reasoning

    # Canonicalize allowed_platforms (DOM-scraped payout cards/icons take precedence when available)
    gemini_platforms = _normalize_canonical_platforms([*afd.allowed_platforms, *afd.supported_platforms])
    if scraped_platforms:
        final_platforms = list(scraped_platforms)
    else:
        final_platforms = gemini_platforms
    afd.allowed_platforms = final_platforms
    afd.supported_platforms = final_platforms

    # Merge per-platform payouts and YouTube-specific RPM / Min Payout
    merged_payouts: dict[str, dict[str, float]] = {}
    for item in afd.platform_payout_items:
        norm_p = _normalize_canonical_platforms([item.platform])
        if norm_p:
            merged_payouts[norm_p[0]] = {
                "rpm_usd": float(item.rpm_usd),
                "min_payout_usd": float(item.min_payout_usd),
                "max_payout_usd": float(item.max_payout_usd),
            }
    if scraped_payouts:
        merged_payouts.update(scraped_payouts)

    if scraped_yt_rpm > 0:
        afd.youtube_rpm_usd = scraped_yt_rpm
        afd.rpm_usd = scraped_yt_rpm
    elif "YouTube" in merged_payouts and merged_payouts["YouTube"].get("rpm_usd", 0.0) > 0:
        afd.youtube_rpm_usd = float(merged_payouts["YouTube"]["rpm_usd"])
        afd.rpm_usd = afd.youtube_rpm_usd
    elif "YouTube" in final_platforms and afd.youtube_rpm_usd <= 0 and afd.rpm_usd > 0:
        afd.youtube_rpm_usd = afd.rpm_usd

    if scraped_yt_min_payout > 0:
        afd.youtube_min_payout_usd = scraped_yt_min_payout
    elif "YouTube" in merged_payouts and merged_payouts["YouTube"].get("min_payout_usd", 0.0) > 0:
        afd.youtube_min_payout_usd = float(merged_payouts["YouTube"]["min_payout_usd"])

    # HARD PLATFORM GATE (YouTube Shorts OR TikTok supported!)
    has_yt = "YouTube" in final_platforms
    has_tt = "TikTok" in final_platforms
    afd.edit_rules.allows_youtube_shorts = has_yt

    tt_rpm = float((merged_payouts.get("TikTok") or {}).get("rpm_usd") or 0.0)
    if not has_yt and has_tt and tt_rpm > 0:
        afd.rpm_usd = tt_rpm

    if not (has_yt or has_tt):
        audit.conditions_passed = False
        audit.condition_grade = "REJECT"
        allowed_str = ", ".join(final_platforms) if final_platforms else "None detected"
        plat_warning = f"Neither YouTube Shorts nor TikTok is allowed on this campaign (Allowed: {allowed_str})"
        audit.grade_reasoning = f"Rejected because neither YouTube Shorts nor TikTok is allowed (Allowed: {allowed_str}). Clip Factory supports YouTube Shorts and TikTok."
        audit.condition_notes = [
            plat_warning,
            *[n for n in audit.condition_notes if "not allowed on this campaign" not in n.lower()],
        ]
    else:
        # Remove any stale Gemini "YouTube not allowed" warning when TikTok IS allowed!
        if has_tt and not has_yt:
            audit.condition_notes = [
                n for n in audit.condition_notes
                if "youtube shorts is not allowed" not in n.lower() and "only supports youtube" not in n.lower()
            ]
            if "only supports youtube" in (audit.grade_reasoning or "").lower() or "youtube shorts is not allowed" in (audit.grade_reasoning or "").lower():
                audit.grade_reasoning = "TikTok is allowed on this campaign (YouTube Shorts is not listed)."

        effective_rpm = afd.youtube_rpm_usd if (has_yt and afd.youtube_rpm_usd > 0) else (tt_rpm if (has_tt and tt_rpm > 0) else afd.rpm_usd)
        plat_lbl = "YouTube/TikTok" if (has_yt and has_tt) else ("YouTube" if has_yt else "TikTok")
        if effective_rpm > 0 and effective_rpm < settings.min_rpm_usd:
            audit.conditions_passed = False
            audit.condition_grade = "REJECT"
            rpm_reason = f"Rejected because {plat_lbl} RPM (${effective_rpm:.2f}/1k) is below the ${settings.min_rpm_usd:.2f}/1k minimum threshold."
            audit.grade_reasoning = rpm_reason if not audit.grade_reasoning or "youtube" in audit.grade_reasoning.lower() else f"{rpm_reason} {audit.grade_reasoning}"
            if not any("below the $" in n.lower() or "fails the $" in n.lower() for n in audit.condition_notes):
                audit.condition_notes.insert(0, rpm_reason)

    if afd.remaining_budget_usd > 0 and afd.remaining_budget_usd < settings.min_budget_remaining_usd:
        audit.conditions_passed = False
        audit.condition_grade = "REJECT"
        audit.grade_reasoning = f"Rejected because remaining budget (${afd.remaining_budget_usd:.0f}) is below the ${settings.min_budget_remaining_usd:.0f} minimum threshold."

    # Synthesize deterministic fallback rule_verdicts if Gemini omitted key blockers
    existing_verdict_rules = " ".join(v.rule.lower() for v in audit.rule_verdicts)
    if blocker_fan_page and "fan page" not in existing_verdict_rules:
        audit.rule_verdicts.insert(0, RuleVerdict(
            rule="Dedicated creator fan page required",
            category="account",
            status="CANNOT",
            reason="Your Account Profile uses general clipping channels, which this brief rejects.",
        ))
    if blocker_followers and "follower" not in existing_verdict_rules:
        audit.rule_verdicts.insert(0, RuleVerdict(
            rule=f"{afd.edit_rules.min_followers_required}+ followers/subscribers required",
            category="account",
            status="CANNOT",
            reason=f"Your Account Profile currently has max {my_max_foll} followers.",
        ))
    if afd.edit_rules.requires_logo_or_watermark and "watermark" not in existing_verdict_rules and "logo" not in existing_verdict_rules:
        has_wm_url = bool(afd.edit_rules.brand_asset_urls)
        audit.rule_verdicts.append(RuleVerdict(
            rule=f"Brand watermark/logo ({afd.edit_rules.logo_position.replace('_', ' ')})",
            category="editing",
            status="CAN" if has_wm_url else "CHECK",
            reason=(
                "Watermark link detected — auto-downloads, removes green/solid BG, and layers in corner safe zone."
                if has_wm_url
                else "Watermark required by brief — auto-applies if inside footage Drive folder, or paste link on card."
            ),
        ))

    result = audit.model_dump()
    result["auto_filled_data"]["platform_payouts"] = merged_payouts

    # Wire structured doc_visual_style directly into edit_rules['sample_style'] when doc images or non-default framing exist!
    dvs = result["auto_filled_data"]["edit_rules"].get("doc_visual_style") or {}
    if doc_images or dvs.get("framing_mode") not in (None, "", "vertical_9_16") or dvs.get("caption_preset") not in (None, "", "hormozi_pop"):
        result["auto_filled_data"]["edit_rules"].setdefault("sample_style", {
            "layout_style": "split_screen" if dvs.get("framing_mode") == "split_screen" else "single_speaker",
            "framing_mode": dvs.get("framing_mode") or "vertical_9_16",
            "caption_preset": dvs.get("caption_preset") or "hormozi_pop",
            "caption_position": dvs.get("caption_position") or "bottom",
            "caption_color_hex": dvs.get("caption_color_hex") or "#FFFF00",
            "uses_top_hook_box": bool(dvs.get("uses_top_hook_box", False)),
            "top_hook_box_style": dvs.get("top_hook_box_style") or "none",
            "uses_broll_overlays": bool(afd.edit_rules.allow_broll_overlays),
            "uses_logo_popups": bool(afd.edit_rules.allow_broll_overlays),
            "zoom_intensity": "subtle" if afd.edit_rules.allow_zoom_sfx else "none",
            "style_summary": dvs.get("visual_summary") or afd.edit_rules.doc_visual_notes[:160] or "Learned from brief reference images",
            "source": "doc_reference_images",
        })
    return result


def compute_clip_compliance(
    clip: dict[str, Any],
    rules: dict[str, Any] | None,
    *,
    has_brand_logo: bool = False,
) -> dict[str, Any]:
    """
    Deterministic per-clip brief compliance scorecard displayed on /review before human approval.
    Verifies duration, @mentions, #hashtags, banned words, watermark availability, and prohibited effects.
    """
    r = rules or {}
    items: list[dict[str, Any]] = []
    title = str(clip.get("title") or "")
    desc = str(clip.get("description") or "")
    full_txt = f"{title} {desc}".lower()
    dur = float(clip.get("duration_sec") or 0.0)

    # 1. Clip length check
    min_s = int(r.get("min_clip_seconds") or 15)
    max_s = min(60, int(r.get("max_clip_seconds") or 60))
    dur_ok = (dur >= max(1.0, min_s - 0.5)) and (dur <= max_s + 0.5)
    items.append({
        "label": f"Length {dur:.0f}s ({min_s}–{max_s}s)",
        "ok": dur_ok,
        "detail": "Within brief length range" if dur_ok else f"Outside {min_s}–{max_s}s rule",
    })

    # 2. Watermark / logo check
    if r.get("requires_logo_or_watermark"):
        items.append({
            "label": "Watermark / Logo",
            "ok": bool(has_brand_logo),
            "detail": "Downloaded & auto-applied" if has_brand_logo else "Required by brief — add logo URL on Campaigns",
        })

    # 3. Hashtags compliance
    if r.get("forbid_hashtags"):
        has_hash = bool(re.search(r"(?<!\w)#[A-Za-z0-9_]+", f"{title} {desc}"))
        items.append({
            "label": "No #Hashtags",
            "ok": not has_hash,
            "detail": "Zero hashtags (compliant)" if not has_hash else "Found forbidden #hashtag in title/description",
        })
    elif r.get("required_hashtags"):
        missing_h = [h for h in r["required_hashtags"] if str(h).strip().lower() not in full_txt]
        items.append({
            "label": "Required #Hashtags",
            "ok": not missing_h,
            "detail": "All present" if not missing_h else f"Missing: {', '.join(missing_h)}",
        })

    # 4. @Mentions compliance
    if r.get("forbid_mentions"):
        has_at = bool(re.search(r"(?<!\w)@[A-Za-z0-9_.-]+", f"{title} {desc}"))
        items.append({
            "label": "No @Mentions",
            "ok": not has_at,
            "detail": "Zero @mentions (compliant)" if not has_at else "Found forbidden @mention",
        })
    else:
        mbp = r.get("required_mentions_by_platform") if isinstance(r.get("required_mentions_by_platform"), dict) else {}
        allowed_plats = [str(p).lower() for p in (clip.get("allowed_platforms") or r.get("allowed_platforms") or [])]
        plat_k = "tiktok" if ("tiktok" in allowed_plats and "youtube" not in allowed_plats) else "youtube"
        req_m = [str(m).strip() for m in (mbp.get(plat_k) or r.get("required_mentions") or []) if str(m).strip()]
        if req_m:
            missing_m = [m for m in req_m if m.lower() not in full_txt]
            items.append({
                "label": f"Required {plat_k.title()} @Tag",
                "ok": not missing_m,
                "detail": "Present" if not missing_m else f"Missing: {', '.join(missing_m)}",
            })

    # 5. Banned words check
    banned = [str(w).strip() for w in (r.get("banned_words") or []) if str(w).strip()]
    if banned:
        hit_b = [w for w in banned if w.lower() in full_txt]
        items.append({
            "label": "No Banned Words",
            "ok": not hit_b,
            "detail": "Clean" if not hit_b else f"Found banned: {', '.join(hit_b)}",
        })

    passed = sum(1 for it in items if it["ok"])
    return {
        "passed": passed,
        "total": len(items),
        "all_ok": passed == len(items),
        "items": items,
    }
