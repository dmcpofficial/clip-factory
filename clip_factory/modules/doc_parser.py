from __future__ import annotations

import re
from typing import Any, Literal

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import settings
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


class CampaignRules(BaseModel):
    campaign_summary: str = Field(default="", description="Short summary of campaign requirements.")
    allows_youtube_shorts: bool = Field(default=True, description="Whether YouTube Shorts are eligible.")
    min_clip_seconds: int = Field(default=15, description="Minimum allowed clip length in seconds.")
    max_clip_seconds: int = Field(default=58, description="Maximum allowed clip length in seconds.")
    required_title_text: str = Field(default="", description="Exact phrase, name, or format required in the video Title/Caption if stated (e.g. 'Tucker Carlson').")
    required_hashtags: list[str] = Field(default_factory=list, description="Exact required #hashtags for title/description (include leading #).")
    target_countries: list[str] = Field(
        default_factory=list,
        description="Target audience countries or regions stated in the campaign brief/rules/requirements (e.g. ['US', 'Canada', 'UK', 'Australia', 'Tier 1']).",
    )
    required_mentions: list[str] = Field(default_factory=list, description="Exact required @mentions or links (include leading @).")
    required_description_text: str = Field(default="", description="Any mandatory caption, description, disclosure, or pinned text required by the campaign.")
    raw_rules_excerpt: str = Field(default="", description="Verbatim key rules text covering title, caption, description, hashtag, mention, and editing requirements from the web page / Notion / Google Doc.")
    banned_words: list[str] = Field(default_factory=list, description="Forbidden words or topics.")
    requires_logo_or_watermark: bool = Field(default=False, description="Whether a specific logo/overlay is required.")
    logo_instructions: str = Field(default="", description="Logo/watermark placement instructions if required.")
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
    source_media_urls: list[str] = Field(default_factory=list, description="YouTube/Google Drive/Dropbox RAW source footage URLs to clip.")
    example_clip_urls: list[str] = Field(default_factory=list, description="Example/sample clip URLs shown as editing references.")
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
    editor_can_do: Literal["YES", "PARTIAL", "NO"] = Field(
        description="YES if our automated video editor handles all rules, PARTIAL if minor caveats, NO if impossible (e.g. requires UGC/webcam/voiceover)."
    )
    matched_requirements: list[str] = Field(default_factory=list, description="Campaign rules our automated editor handles.")
    unsupported_requirements: list[str] = Field(default_factory=list, description="Campaign rules our automated editor CANNOT do.")
    auto_filled_data: AutoFilledCampaignData = Field(default_factory=AutoFilledCampaignData)


GOOGLE_DOC_ID_RE = re.compile(r"docs\.google\.com/document/d/([a-zA-Z0-9_-]+)")
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")


def _to_export_url(doc_url: str) -> str:
    match = GOOGLE_DOC_ID_RE.search(doc_url)
    if match:
        doc_id = match.group(1)
        return f"https://docs.google.com/document/d/{doc_id}/export?format=txt"
    return doc_url


async def fetch_doc_text(doc_url: str) -> str:
    """Fetch plain text from a public Google Doc URL or fallback web URL."""
    export_url = _to_export_url(doc_url.strip())
    async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
        resp = await client.get(
            export_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ClipFactory/1.0"},
        )
        resp.raise_for_status()
        text = resp.text
        if "<html" in text[:500].lower():
            # Strip basic HTML tags if not a plain-text export
            text = re.sub(r"<script[\s\S]*?</script>", " ", text, flags=re.I)
            text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text)
        return text.strip()


def _extract_urls_from_text(text: str) -> list[str]:
    urls = URL_RE.findall(text)
    seen: set[str] = set()
    cleaned: list[str] = []
    for url in urls:
        u = url.rstrip(".,;:")
        if any(host in u.lower() for host in ("youtube.com", "youtu.be", "drive.google.com", "dropbox.com", "vimeo.com")):
            if u not in seen:
                seen.add(u)
                cleaned.append(u)
    return cleaned


def parse_rules_with_gemini(raw_text: str) -> dict[str, Any]:
    """Use Gemini Structured JSON Output to extract strict campaign rules."""
    extracted_urls = _extract_urls_from_text(raw_text)

    if not settings.gemini_api_key:
        # Graceful offline fallback so the app can still be tested before adding API key
        fallback = CampaignRules(
            campaign_summary="Parsed locally (GEMINI_API_KEY not set).",
            source_media_urls=extracted_urls,
        )
        return fallback.model_dump()

    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = (
        "You are a strict compliance parser for Content Rewards clipping campaigns.\n"
        "Extract every rule from the campaign guidelines document below into the exact JSON schema.\n"
        "Pay special attention to YouTube Shorts eligibility, required hashtags, mentions, "
        "minimum/maximum clip length, banned topics, watermark rules, submission deadlines, "
        "and any YouTube / Google Drive links to raw footage.\n\n"
        f"DOCUMENT TEXT:\n{raw_text[:45000]}"
    )

    response = generate_content_with_fallback(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CampaignRules,
            temperature=0.1,
        ),
    )

    parsed = CampaignRules.model_validate_json(response.text)
    merged_urls = list(dict.fromkeys([*parsed.source_media_urls, *extracted_urls]))
    parsed.source_media_urls = merged_urls
    return parsed.model_dump()


async def parse_campaign_doc(doc_url: str) -> dict[str, Any]:
    """Fetch a Google Doc (or raw rules text) and return structured campaign rules JSON."""
    if doc_url.strip().startswith(("http://", "https://")):
        raw_text = await fetch_doc_text(doc_url)
    else:
        raw_text = doc_url
    return parse_rules_with_gemini(raw_text)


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
    doc_footage = _extract_urls_from_text(doc_text) if doc_text else []
    merged_footage = list(dict.fromkeys([*scraped_footage, *doc_footage]))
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

    prompt = f"""You are a strict Content Rewards Campaign Auditor for an automated YouTube Shorts clipping pipeline.
Perform TWO audits and return ONLY valid JSON matching the schema:

### AUDIT 1: CONDITION GRADE (`condition_grade`, `conditions_passed`, `condition_notes`)
Evaluate profitability and eligibility using these hard rules:
- Minimum RPM: >= ${settings.min_rpm_usd:.2f} per 1,000 views
- Minimum Remaining Budget: >= ${settings.min_budget_remaining_usd:.0f} (and ideally >= {settings.min_budget_remaining_pct:.0f}% remaining)
  IMPORTANT: On Content Rewards, the Budget widget displays "$SPENT / $TOTAL" followed by "$REMAINING still up for grabs". Always extract the REMAINING amount (e.g. "$4,707 still up for grabs", or TOTAL - SPENT) as `remaining_budget_usd` — NEVER the spent amount!
- Platform Eligibility (SOURCE OF TRUTH): The live Content Rewards platform payout cards (`SCRAPED ALLOWED PLATFORMS` below) are the authoritative source of truth. If "YouTube" appears in `SCRAPED ALLOWED PLATFORMS` (meaning a live YouTube payout card exists on the campaign page), then YouTube Shorts IS ALLOWED for payout — even if an older bullet in the Google Doc only mentions TikTok/Instagram! Do NOT reject the campaign for YouTube eligibility when YouTube has a live payout card.
- Minimum views per clip for payout should be reasonable (e.g., <= 50,000 views, or 0 if not stated).
- Grade A = strong RPM (>= $1.25/1k) + strong remaining budget + YouTube allowed + clear rules/footage; B = passes all thresholds cleanly (e.g. RPM at $1.00-$1.24 floor or minor missing details); C = borderline/missing numeric details; REJECT = fails RPM, remaining budget, or YouTube has NO payout card / is not allowed.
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
Extract exact Campaign Name, Creator/Brand, RPM ($/1k), YouTube-specific RPM & Min Payout (if YouTube is allowed), Total Budget ($), Remaining Budget ($) (use "$X still up for grabs" / remaining, NOT spent!), Remaining Budget %, Min Views for Payout, `allowed_platforms` (ONLY canonical names: "YouTube", "TikTok", "Instagram", "X", "Facebook"), Google Doc/Notion Rules URL, `source_media_urls` (ONLY the raw long-form source videos to clip), `example_clip_urls` (put any "Example clip" / "Sample video" / "Watch example" reference links HERE!), and structured `edit_rules`.

CAMPAIGN URL: {platform_url}
PAGE TITLE: {scraped.get('page_title', '')}
SCRAPED ALLOWED PLATFORMS (from payout cards & top bar icons): {scraped_platforms}
SCRAPED PER-PLATFORM PAYOUT CARDS: {scraped_payouts}
DETECTED GOOGLE DOC URL: {rules_doc_url}
DETECTED MEDIA LINKS: {merged_footage}

--- SCRAPED CAMPAIGN PAGE TEXT ---
{str(scraped.get('raw_text') or '')[:26000]}

--- LINKED GOOGLE DOC RULES TEXT (IF ANY) ---
{doc_text[:22000] if doc_text else '(No linked Google Doc found)'}
"""

    response = generate_content_with_fallback(
        contents=prompt,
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

    # Keep example/sample clip URLs separate from raw source_media_urls
    example_urls = list(dict.fromkeys([*afd.example_clip_urls, *afd.edit_rules.example_clip_urls]))
    afd.example_clip_urls = example_urls
    afd.edit_rules.example_clip_urls = example_urls

    # Prefer Gemini's filtered raw source videos (which exclude "Example clip" links); fall back to merged_footage if empty
    gemini_media = list(dict.fromkeys([*afd.source_media_urls, *afd.edit_rules.source_media_urls]))
    all_media = gemini_media if gemini_media else [u for u in merged_footage if u not in example_urls]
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

    # HARD V1 YOUTUBE GATE
    if "YouTube" not in final_platforms:
        audit.conditions_passed = False
        audit.condition_grade = "REJECT"
        afd.edit_rules.allows_youtube_shorts = False
        allowed_str = ", ".join(final_platforms) if final_platforms else "None detected"
        yt_warning = f"YouTube Shorts is not allowed on this campaign (Allowed: {allowed_str})"
        audit.grade_reasoning = f"Rejected because YouTube Shorts is not allowed on this campaign (Allowed: {allowed_str}). Clip Factory V1 only supports YouTube Shorts."
        audit.condition_notes = [
            yt_warning,
            *[n for n in audit.condition_notes if "youtube shorts is not allowed" not in n.lower()],
        ]
    else:
        afd.edit_rules.allows_youtube_shorts = True
        effective_rpm = afd.youtube_rpm_usd if afd.youtube_rpm_usd > 0 else afd.rpm_usd
        if effective_rpm > 0 and effective_rpm < settings.min_rpm_usd:
            audit.conditions_passed = False
            audit.condition_grade = "REJECT"
            audit.grade_reasoning = f"Rejected because YouTube RPM (${effective_rpm:.2f}/1k) is below the ${settings.min_rpm_usd:.2f}/1k minimum threshold."

    if afd.remaining_budget_usd > 0 and afd.remaining_budget_usd < settings.min_budget_remaining_usd:
        audit.conditions_passed = False
        audit.condition_grade = "REJECT"
        audit.grade_reasoning = f"Rejected because remaining budget (${afd.remaining_budget_usd:.0f}) is below the ${settings.min_budget_remaining_usd:.0f} minimum threshold."

    result = audit.model_dump()
    result["auto_filled_data"]["platform_payouts"] = merged_payouts
    return result
