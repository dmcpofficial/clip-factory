from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from playwright.async_api import BrowserContext, Page, async_playwright

from config import settings
from modules.doc_parser import fetch_doc_text


RPM_RE = re.compile(r"\$\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/|per)\s*(?:1k|1,000|k)", re.I)
MONEY_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?")
PCT_RE = re.compile(r"([0-9]{1,3}(?:\.[0-9]+)?)\s*%")

FOOTAGE_HOSTS = (
    "youtube.com",
    "youtu.be",
    "drive.google.com",
    "dropbox.com",
    "vimeo.com",
    "frame.io",
    "mega.nz",
    "onedrive.live.com",
    "1drv.ms",
    "box.com",
    "wetransfer.com",
    "we.tl",
    "photos.google.com",
    "twitch.tv",
    "kick.com",
    "rumble.com",
    "mediafire.com",
    "pcloud.link",
    "sync.com",
)

NOISE_LINK_SUBSTRINGS = (
    "contentrewards.com/c/",
    "accounts.google.com",
    "policies.google.com",
    "support.google.com",
    "notion.so/login",
    "notion.com/login",
    "notion.so/product",
    "notion.com/product",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "w3.org/",
)


def _is_useful_external_link(url: str, source_doc_url: str = "") -> bool:
    u = (url or "").strip().rstrip(".,;:")
    if not u.startswith(("http://", "https://")):
        return False
    low = u.lower()
    if any(noise in low for noise in NOISE_LINK_SUBSTRINGS):
        return False
    # Ignore same-page #anchor links pointing back to the Notion/Doc itself
    if source_doc_url:
        base_doc = source_doc_url.split("#", 1)[0].split("?", 1)[0].rstrip("/").lower()
        base_u = u.split("#", 1)[0].split("?", 1)[0].rstrip("/").lower()
        if base_u == base_doc:
            return False
    return True


def _is_footage_or_asset_link(url: str) -> bool:
    low = (url or "").lower()
    if any(host in low for host in FOOTAGE_HOSTS):
        parsed_u = urlparse(url)
        return len(parsed_u.path.strip("/")) >= 2
    if re.search(r"\.(?:mp4|mov|mkv|webm|m4v|zip)(?:\?|$)", low):
        return True
    return False

LOGIN_URL_MARKERS = ("/login", "/signin", "/sign-in", "/auth", "accounts.google.com")

STEALTH_INIT_SCRIPT = """
Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
"""


class CRLoginRequiredError(RuntimeError):
    """Raised when the saved Content Rewards Playwright session is not logged in."""


def _state_file() -> Path:
    return settings.cr_session_dir / ".cr_session_state.json"


def _save_cr_session_state(logged_in: bool, detail: str = "") -> None:
    settings.cr_session_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "logged_in": bool(logged_in),
        "detail": detail,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _state_file().write_text(json.dumps(payload, indent=2), encoding="utf-8")


def get_cr_session_status() -> dict[str, Any]:
    """Return fast local status of the persistent Content Rewards session for UI badges."""
    sf = _state_file()
    if sf.exists():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            return {
                "logged_in": bool(data.get("logged_in", False)),
                "detail": str(data.get("detail") or ""),
                "updated_at": str(data.get("updated_at") or ""),
            }
        except Exception:
            pass
    return {"logged_in": False, "detail": "Not signed in yet", "updated_at": ""}


async def _launch_cr_context(playwright, *, headless: bool) -> BrowserContext:
    profile_dir = settings.cr_session_dir
    profile_dir.mkdir(parents=True, exist_ok=True)
    context = await playwright.chromium.launch_persistent_context(
        user_data_dir=str(profile_dir),
        headless=headless,
        viewport={"width": 1366, "height": 900},
        args=[
            "--disable-blink-features=AutomationControlled",
            "--no-first-run",
            "--no-default-browser-check",
        ],
        ignore_default_args=["--enable-automation"],
    )
    await context.add_init_script(STEALTH_INIT_SCRIPT)
    return context


async def _is_cr_authenticated(context: BrowserContext, page: Page) -> bool:
    """Verify the CR Playwright page is genuinely logged in (not on sign-in screen)."""
    current_url = (page.url or "").lower()
    if any(marker in current_url for marker in LOGIN_URL_MARKERS):
        return False

    try:
        body_text = (await page.inner_text("body") or "").strip()
    except Exception:
        body_text = ""

    lower = body_text.lower()
    # Strong signs of unauthenticated gate
    if (
        "sign in to continue" in lower
        or "log in to your account" in lower
        or "continue with google" in lower
        or ("sign in" in lower[:400] and "sign up" in lower[:400] and "my campaigns" not in lower and "payout" not in lower)
    ):
        return False

    # Check if auth/session cookies exist for contentrewards or whop
    try:
        cookies = await context.cookies()
        cr_cookies = [
            c
            for c in cookies
            if any(dom in (c.get("domain") or "").lower() for dom in ("contentrewards", "whop", "supabase", "clerk"))
        ]
        if not cr_cookies and ("log in" in lower[:500] or "sign in" in lower[:500]):
            return False
    except Exception:
        pass

    return len(body_text) > 80


def _parse_money(raw_num: str, suffix: str | None) -> float:
    val = float(raw_num.replace(",", ""))
    if suffix and suffix.lower() == "k":
        val *= 1_000.0
    elif suffix and suffix.lower() == "m":
        val *= 1_000_000.0
    return val


def parse_campaign_card_text(text: str, href: str) -> dict[str, Any] | None:
    """Parse RPM, budget, and platform eligibility from a Content Rewards card's visible text."""
    lower = text.lower()
    if "youtube" not in lower and "shorts" not in lower and "yt" not in lower:
        platforms = ["unknown"]
    else:
        platforms = ["youtube_shorts"]

    rpm_match = RPM_RE.search(text)
    rpm_usd = float(rpm_match.group(1)) if rpm_match else 0.0

    money_matches = MONEY_RE.findall(text)
    amounts = [_parse_money(n, s) for n, s in money_matches]
    total_budget = max(amounts) if amounts else 0.0
    remaining_budget = min(amounts) if len(amounts) >= 2 else total_budget

    pct_match = PCT_RE.search(text)
    if pct_match:
        pct_val = float(pct_match.group(1))
        remaining_pct = max(0.0, 100.0 - pct_val) if "paid" in lower else pct_val
    elif total_budget > 0:
        remaining_pct = round((remaining_budget / total_budget) * 100.0, 1)
    else:
        remaining_pct = 0.0

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    name = lines[0][:120] if lines else "Untitled Campaign"
    creator = lines[1][:80] if len(lines) > 1 else ""

    ext_id = hashlib.sha256(href.encode("utf-8")).hexdigest()[:16]
    return {
        "external_id": ext_id,
        "name": name,
        "creator_name": creator,
        "platform_url": href,
        "rpm_usd": rpm_usd,
        "total_budget_usd": total_budget,
        "remaining_budget_usd": remaining_budget,
        "remaining_budget_pct": remaining_pct,
        "platforms": platforms,
    }


def passes_profitability_filter(campaign: dict[str, Any]) -> bool:
    if "youtube_shorts" not in campaign.get("platforms", []):
        return False
    if float(campaign.get("rpm_usd", 0.0)) < settings.min_rpm_usd:
        return False
    if float(campaign.get("remaining_budget_usd", 0.0)) < settings.min_budget_remaining_usd:
        return False
    if float(campaign.get("remaining_budget_pct", 0.0)) < settings.min_budget_remaining_pct:
        return False
    return True


async def scan_content_rewards(
    url: str | None = None,
    *,
    apply_filters: bool = True,
    max_scrolls: int = 6,
) -> list[dict[str, Any]]:
    """Scan Content Rewards Discover page using the persistent cr_session Playwright profile."""
    target_url = url or settings.content_rewards_url
    discovered: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    async with async_playwright() as p:
        context = await _launch_cr_context(p, headless=settings.playwright_headless)
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(target_url, wait_until="domcontentloaded", timeout=45_000)
            await page.wait_for_timeout(3500)

            authed = await _is_cr_authenticated(context, page)
            _save_cr_session_state(authed, "Checked during Discover scan")

            for _ in range(max_scrolls):
                await page.mouse.wheel(0, 1400)
                await page.wait_for_timeout(1200)

            cards = await page.eval_on_selector_all(
                "a[href]",
                """(anchors) => anchors.map(a => ({
                    href: a.href,
                    text: (a.innerText || '').trim()
                })).filter(item => item.text.length > 20 && item.href.startsWith('http'))""",
            )

            base_host = urlparse(target_url).netloc.lower()
            for card in cards:
                href = str(card.get("href", "")).strip()
                text = str(card.get("text", "")).strip()
                if not href or href in seen_urls:
                    continue
                if base_host and base_host not in urlparse(href).netloc.lower():
                    continue
                if "$" not in text:
                    continue
                seen_urls.add(href)

                parsed = parse_campaign_card_text(text, href)
                if not parsed:
                    continue
                if apply_filters and not passes_profitability_filter(parsed):
                    continue
                discovered.append(parsed)
        finally:
            await context.close()

    return discovered


async def open_hunter_login_session(url: str | None = None) -> None:
    """
    Launch a headed (headless=False) persistent Chromium context at storage/profiles/cr_session
    and open https://contentrewards.com/c/discover so the user can log in once.
    All cookies and localStorage remain persisted when the user closes the browser.
    """
    target = url or settings.content_rewards_url
    async with async_playwright() as p:
        context = await _launch_cr_context(p, headless=False)
        page = context.pages[0] if context.pages else await context.new_page()
        await page.goto(target, wait_until="domcontentloaded", timeout=45_000)

        # Periodically update session state while the user signs in until the browser closes
        last_authed = False
        while not page.is_closed():
            try:
                last_authed = await _is_cr_authenticated(context, page)
                if last_authed:
                    _save_cr_session_state(True, "Authenticated via CR Login Browser")
                await page.wait_for_timeout(2000)
            except Exception:
                break

        if not last_authed:
            # Final cookie check before context closes
            try:
                cookies = await context.cookies()
                has_cr_cookie = any(
                    any(d in (c.get("domain") or "").lower() for d in ("contentrewards", "whop", "supabase", "clerk"))
                    for c in cookies
                )
                _save_cr_session_state(has_cr_cookie, "Session saved on browser close")
            except Exception:
                pass

        await context.close()


CANONICAL_PLATFORMS = ("YouTube", "TikTok", "Instagram", "X", "Facebook")

MIN_PAYOUT_RE = re.compile(r"min(?:imum)?\s*payout\s*[:\-]?\s*\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?:[ \t]*([kKmM])\b)?", re.I)
MAX_PAYOUT_RE = re.compile(r"max(?:imum)?\s*payout\s*[:\-]?\s*\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?:[ \t]*([kKmM])\b)?", re.I)
CARD_RPM_RE = re.compile(
    r"(?:\$\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/|per)\s*(?:1k|1,000|k)|per\s*(?:1k|1,000)\s*views?(?:\s*up\s*to)?\s*[:\-]?\s*\$\s*([0-9]+(?:\.[0-9]+)?))",
    re.I,
)


def normalize_platform_name(raw: str) -> str | None:
    s = (raw or "").strip().lower()
    if not s:
        return None
    if "youtube" in s or "yt shorts" in s or s in ("yt", "shorts"):
        return "YouTube"
    if "tiktok" in s or "tik tok" in s:
        return "TikTok"
    if "instagram" in s or "ig reels" in s or s in ("ig", "insta"):
        return "Instagram"
    if "facebook" in s or s in ("fb", "fb reels"):
        return "Facebook"
    if s in ("x", "twitter", "x/twitter", "x (twitter)") or "twitter" in s:
        return "X"
    return None


def _parse_payout_card_numbers(card_text: str) -> dict[str, float]:
    rpm = 0.0
    m_rpm = CARD_RPM_RE.search(card_text)
    if m_rpm:
        rpm = float(m_rpm.group(1) or m_rpm.group(2) or 0.0)
    else:
        # Handle layout where "$2.50" appears on the line before "Per 1K views"
        m_alt = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)\s*\n\s*per\s*1k", card_text, re.I)
        if m_alt:
            rpm = float(m_alt.group(1))

    min_p = 0.0
    m_min = MIN_PAYOUT_RE.search(card_text)
    if m_min:
        min_p = _parse_money(m_min.group(1), m_min.group(2))
    else:
        m_min_alt = re.search(r"min(?:imum)?\s*payout[^\$\n]*\n?[ \t]*\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?:[ \t]*([kKmM])\b)?", card_text, re.I)
        if m_min_alt:
            min_p = _parse_money(m_min_alt.group(1), m_min_alt.group(2))

    max_p = 0.0
    m_max = MAX_PAYOUT_RE.search(card_text)
    if m_max:
        max_p = _parse_money(m_max.group(1), m_max.group(2))
    else:
        m_max_alt = re.search(r"max(?:imum)?\s*payout[^\$\n]*\n?[ \t]*\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?:[ \t]*([kKmM])\b)?", card_text, re.I)
        if m_max_alt:
            max_p = _parse_money(m_max_alt.group(1), m_max_alt.group(2))

    return {
        "rpm_usd": round(rpm, 2),
        "min_payout_usd": round(min_p, 2),
        "max_payout_usd": round(max_p, 2),
    }


async def _extract_platform_payout_cards(page: Page) -> dict[str, dict[str, float]]:
    """
    Scrape platform payout cards titled YouTube, TikTok, Instagram, X, Facebook
    containing 'Per 1K views', 'Min payout', 'Max payout'.
    """
    try:
        raw_cards: list[dict[str, str]] = await page.evaluate(
            """() => {
                const results = [];
                const platformNames = ['youtube', 'tiktok', 'instagram', 'facebook', 'x', 'twitter'];
                const candidates = document.querySelectorAll('div, section, article, li');
                for (const el of candidates) {
                    const txt = (el.innerText || '').trim();
                    if (txt.length < 18 || txt.length > 420) continue;
                    const lower = txt.toLowerCase();
                    if (!(lower.includes('per 1k') || lower.includes('min payout') || lower.includes('max payout') || lower.includes('/ 1k') || lower.includes('/1k'))) {
                        continue;
                    }
                    const firstLine = (txt.split('\\n').map(s => s.trim()).filter(Boolean)[0] || '').toLowerCase();
                    const matched = platformNames.find(p => firstLine === p || firstLine.startsWith(p + ' ') || firstLine.includes(p + ' shorts') || firstLine.includes(p + ' reels'));
                    if (matched) {
                        results.push({ platform: matched, text: txt });
                    }
                }
                return results;
            }"""
        )
    except Exception:
        raw_cards = []

    payouts: dict[str, dict[str, float]] = {}
    for card in raw_cards:
        plat = normalize_platform_name(card.get("platform", ""))
        if not plat:
            continue
        parsed = _parse_payout_card_numbers(card.get("text", ""))
        existing = payouts.get(plat)
        if not existing or (parsed["rpm_usd"] > 0 and existing["rpm_usd"] == 0):
            payouts[plat] = parsed
    return payouts


async def _extract_platform_icons(page: Page) -> list[str]:
    """Fallback: scrape platform icons in top metadata bar via aria-label, title, alt, or SVG class."""
    try:
        raw_tokens: list[str] = await page.evaluate(
            """() => {
                const tokens = [];
                const els = document.querySelectorAll('[aria-label], [title], img[alt], svg, [data-platform]');
                for (const el of els) {
                    const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                    if (rect && rect.top > 900) continue; // Focus on top metadata / hero / payout bar
                    const attrs = [
                        el.getAttribute('aria-label') || '',
                        el.getAttribute('title') || '',
                        el.getAttribute('alt') || '',
                        el.getAttribute('data-platform') || '',
                        typeof el.className === 'string' ? el.className : (el.className && el.className.baseVal ? el.className.baseVal : ''),
                        el.id || ''
                    ].join(' ');
                    if (attrs.trim()) tokens.push(attrs);
                }
                return tokens;
            }"""
        )
    except Exception:
        raw_tokens = []

    found: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        for keyword, canonical in (
            ("youtube", "YouTube"),
            ("tiktok", "TikTok"),
            ("instagram", "Instagram"),
            ("facebook", "Facebook"),
            ("twitter", "X"),
        ):
            if keyword in low and canonical not in found:
                found.append(canonical)
        if re.search(r"\b(?:x-icon|icon-x|platform-x|x\s*\(twitter\))\b", low) and "X" not in found:
            found.append("X")
    return found


async def _collect_page_links(page: Page) -> list[str]:
    try:
        hrefs: list[str] = await page.eval_on_selector_all(
            "a[href], [data-url], [data-href]",
            """(els) => els.map(el => el.href || el.getAttribute('data-url') || el.getAttribute('data-href') || '')
                          .filter(u => u && u.startsWith('http'))""",
        )
        return hrefs
    except Exception:
        return []


async def _read_notion_page_via_playwright(context: BrowserContext, notion_url: str) -> tuple[str, list[str]]:
    """
    Open a Notion page (notion.site / notion.so) in Playwright, wait for JS blocks to render,
    expand any collapsed toggles, and extract both the full rules text and all embedded links
    (such as Google Drive footage folders/files, YouTube links, or Google Docs).
    """
    n_page = await context.new_page()
    try:
        await n_page.goto(notion_url, wait_until="domcontentloaded", timeout=45_000)
        try:
            await n_page.wait_for_load_state("networkidle", timeout=10_000)
        except Exception:
            pass
        await n_page.wait_for_timeout(3000)

        # Expand any collapsed Notion toggle blocks so hidden footage/rules links become visible
        try:
            toggles = n_page.locator("[aria-expanded='false'], .notion-toggle-block [role='button']")
            cnt = min(15, await toggles.count())
            for i in range(cnt):
                try:
                    el = toggles.nth(i)
                    if await el.is_visible(timeout=300):
                        await el.click(timeout=600)
                        await n_page.wait_for_timeout(250)
                except Exception:
                    continue
        except Exception:
            pass

        # Scroll down to trigger lazy-loaded Notion blocks
        for _ in range(3):
            try:
                await n_page.mouse.wheel(0, 1400)
                await n_page.wait_for_timeout(500)
            except Exception:
                break

        text = (await n_page.inner_text("body") or "").strip()
        hrefs = await _collect_page_links(n_page)
        text_urls = re.findall(r"https?://[^\s<>\"'\)\]]+", text)
        all_links = list(dict.fromkeys([u.rstrip(".,;:") for u in (hrefs + text_urls)]))
        return text, all_links
    except Exception:
        return "", []
    finally:
        await n_page.close()


async def _read_google_doc_via_playwright(context: BrowserContext, doc_url: str) -> str:
    """Fallback: read an auth-gated Google Doc inside the same authenticated Playwright context."""
    doc_page = await context.new_page()
    try:
        match = re.search(r"docs\.google\.com/document/d/([a-zA-Z0-9_-]+)", doc_url)
        export_url = (
            f"https://docs.google.com/document/d/{match.group(1)}/export?format=txt"
            if match
            else doc_url
        )
        resp = await doc_page.goto(export_url, wait_until="domcontentloaded", timeout=30_000)
        if resp and resp.ok and "accounts.google.com" not in (doc_page.url or ""):
            txt = (await doc_page.inner_text("body") or "").strip()
            if len(txt) > 30:
                return txt

        # If export redirect failed, open the normal doc view and read visible text
        await doc_page.goto(doc_url, wait_until="domcontentloaded", timeout=30_000)
        await doc_page.wait_for_timeout(3000)
        if "accounts.google.com" in (doc_page.url or ""):
            return ""
        return (await doc_page.inner_text("body") or "").strip()
    except Exception:
        return ""
    finally:
        await doc_page.close()


async def scrape_campaign_url(campaign_url: str) -> dict[str, Any]:
    """
    Authenticated 1-URL Content Rewards Campaign Scraper using storage/profiles/cr_session:
    1. Verifies session is logged in (Login Guard -> raises CRLoginRequiredError if not).
    2. Expands hidden rules/brief/terms/assets/footage tabs and extracts full text + links.
    3. Extracts Google Drive footage links, YouTube links, and Google Doc rules URLs.
    4. Fetches Google Doc text via /export?format=txt, falling back to reading it inside
       the same authenticated Playwright context if auth is required.
    """
    target_url = campaign_url.strip()
    if not target_url.startswith(("http://", "https://")):
        raise ValueError("Campaign URL must start with http:// or https://")

    all_text_sections: list[str] = []
    all_hrefs: list[str] = []
    doc_text = ""
    doc_warning = ""

    async with async_playwright() as p:
        context = await _launch_cr_context(p, headless=settings.playwright_headless)
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(target_url, wait_until="domcontentloaded", timeout=45_000)
            try:
                await page.wait_for_load_state("networkidle", timeout=10_000)
            except Exception:
                pass
            await page.wait_for_timeout(2500)

            # Login Guard
            if not await _is_cr_authenticated(context, page):
                _save_cr_session_state(False, "Login required when accessing campaign URL")
                raise CRLoginRequiredError(
                    "Your Content Rewards session is not logged in. "
                    "Click 'Open CR Login Browser', sign into Content Rewards, close the browser, and try again."
                )
            _save_cr_session_state(True, "Verified logged in during campaign analysis")

            page_title = (await page.title() or "").strip()
            base_text = (await page.inner_text("body") or "").strip()
            all_text_sections.append(base_text)
            all_hrefs.extend(await _collect_page_links(page))

            # Scrape Allowed Platforms from BOTH payout cards and top metadata bar icons
            platform_payouts = await _extract_platform_payout_cards(page)
            icon_platforms = await _extract_platform_icons(page)

            # Expand hidden rules, brief, terms, and assets/footage tabs/buttons
            expand_labels = (
                "Show more",
                "Read more",
                "See more",
                "View rules",
                "Rules",
                "Brief",
                "Requirements",
                "Terms",
                "Assets",
                "Footage",
                "Resources",
                "Content",
                "Guidelines",
            )
            for label in expand_labels:
                try:
                    loc = page.locator(f"button:has-text('{label}'), [role='tab']:has-text('{label}')").first
                    if await loc.is_visible(timeout=450):
                        await loc.click(timeout=1200)
                        await page.wait_for_timeout(700)
                        tab_text = (await page.inner_text("body") or "").strip()
                        if tab_text and tab_text not in all_text_sections:
                            all_text_sections.append(tab_text)
                        all_hrefs.extend(await _collect_page_links(page))
                        # Also pick up payout cards if revealed inside a tab
                        more_payouts = await _extract_platform_payout_cards(page)
                        for p_name, p_vals in more_payouts.items():
                            if p_name not in platform_payouts or (p_vals["rpm_usd"] > 0 and platform_payouts[p_name]["rpm_usd"] == 0):
                                platform_payouts[p_name] = p_vals
                except Exception:
                    continue

            # Build canonical allowed_platforms list (payout cards take precedence, icons as fallback/merge)
            allowed_platforms: list[str] = list(platform_payouts.keys())
            if not allowed_platforms:
                allowed_platforms = list(icon_platforms)
            else:
                for p_icon in icon_platforms:
                    if p_icon not in allowed_platforms:
                        allowed_platforms.append(p_icon)

            combined_text = "\n\n--- TAB / EXPANDED VIEW ---\n\n".join(all_text_sections)
            text_urls = re.findall(r"https?://[^\s<>\"'\)\]]+", combined_text)

            doc_urls: list[str] = []
            footage_urls: list[str] = []
            seen_doc: set[str] = set()
            seen_footage: set[str] = set()

            for raw_u in all_hrefs + text_urls:
                u = raw_u.rstrip(".,;:")
                low = u.lower()
                if (
                    "docs.google.com/document/d/" in low
                    or "notion.site/" in low
                    or "notion.so/" in low
                    or "notion.com/" in low
                ):
                    if u not in seen_doc:
                        seen_doc.add(u)
                        doc_urls.append(u)
                elif any(host in low for host in FOOTAGE_HOSTS):
                    parsed_u = urlparse(u)
                    if len(parsed_u.path.strip("/")) >= 2 and u not in seen_footage:
                        seen_footage.add(u)
                        footage_urls.append(u)

            primary_doc_url = doc_urls[0] if doc_urls else ""
            doc_text_parts: list[str] = []
            all_doc_discovered_links: list[str] = []
            seen_doc_links: set[str] = set()

            def _harvest_links(links_list: list[str], origin_url: str) -> None:
                for raw_l in links_list:
                    nl = raw_l.strip().rstrip(".,;:")
                    if not _is_useful_external_link(nl, origin_url):
                        continue
                    if nl not in seen_doc_links:
                        seen_doc_links.add(nl)
                        all_doc_discovered_links.append(nl)
                    if _is_footage_or_asset_link(nl) and nl not in seen_footage:
                        seen_footage.add(nl)
                        footage_urls.append(nl)

            for d_url in doc_urls[:3]:
                low_d = d_url.lower()
                if "notion.site/" in low_d or "notion.so/" in low_d or "notion.com/" in low_d:
                    n_text, n_links = await _read_notion_page_via_playwright(context, d_url)
                    if n_text:
                        doc_text_parts.append(f"=== NOTION PAGE ({d_url}) ===\n{n_text}")
                    else:
                        doc_warning = "Linked Notion page could not be read (may require login); audited using campaign page text."
                    _harvest_links(n_links, d_url)
                    # Follow any nested Google Docs inside the Notion page
                    for nl in n_links:
                        low_nl = nl.lower()
                        if "docs.google.com/document/d/" in low_nl and nl not in seen_doc:
                            seen_doc.add(nl)
                            try:
                                nested_txt = await fetch_doc_text(nl)
                                if not nested_txt or "accounts.google.com" in nested_txt.lower():
                                    nested_txt = await _read_google_doc_via_playwright(context, nl)
                                if nested_txt:
                                    doc_text_parts.append(f"=== LINKED GOOGLE DOC ({nl}) ===\n{nested_txt}")
                                    _harvest_links(re.findall(r"https?://[^\s<>\"'\)\]]+", nested_txt), nl)
                            except Exception:
                                pass
                else:
                    g_text = ""
                    try:
                        g_text = await fetch_doc_text(d_url)
                    except Exception:
                        g_text = ""

                    # If public export failed or returned a Google sign-in page, read inside authenticated Playwright context
                    if not g_text or "accounts.google.com" in g_text.lower() or "sign in" in g_text[:200].lower():
                        pw_doc_text = await _read_google_doc_via_playwright(context, d_url)
                        if pw_doc_text:
                            g_text = pw_doc_text
                        elif not g_text:
                            doc_warning = "Linked Google Doc requires separate Google login; audited using campaign page text."
                    if g_text:
                        doc_text_parts.append(g_text)
                        _harvest_links(re.findall(r"https?://[^\s<>\"'\)\]]+", g_text), d_url)

            if all_doc_discovered_links:
                doc_text_parts.append(
                    "=== ALL LINKS EXTRACTED FROM NOTION / GOOGLE DOC ===\n"
                    + "\n".join(all_doc_discovered_links)
                )

            doc_text = "\n\n".join(doc_text_parts)
        finally:
            await context.close()

    hints = parse_campaign_card_text(combined_text[:4000], target_url) or {}
    yt_payout = platform_payouts.get("YouTube") or {}

    return {
        "platform_url": target_url,
        "page_title": page_title,
        "raw_text": combined_text[:45000],
        "rules_doc_url": primary_doc_url,
        "all_doc_urls": doc_urls,
        "doc_text": doc_text,
        "doc_warning": doc_warning,
        "source_media_urls": footage_urls,
        "allowed_platforms": allowed_platforms,
        "platform_payouts": platform_payouts,
        "youtube_rpm_usd": float(yt_payout.get("rpm_usd") or 0.0),
        "youtube_min_payout_usd": float(yt_payout.get("min_payout_usd") or 0.0),
        "hints": hints,
    }
