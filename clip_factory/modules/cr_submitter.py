from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from playwright.async_api import async_playwright

from config import settings
from modules.campaign_hunter import MONEY_RE, PCT_RE, _parse_money


def check_within_submission_window(uploaded_at_iso: str | None) -> tuple[bool, float]:
    """Verify the clip is still inside the Content Rewards 30-minute submission window."""
    if not uploaded_at_iso:
        return True, 0.0
    try:
        dt = datetime.fromisoformat(uploaded_at_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        elapsed_min = (datetime.now(timezone.utc) - dt).total_seconds() / 60.0
        return elapsed_min <= float(settings.cr_submit_deadline_minutes), round(elapsed_min, 1)
    except Exception:
        return True, 0.0


async def submit_clip_to_content_rewards(
    *,
    campaign_url: str,
    youtube_url: str,
    uploaded_at_iso: str | None = None,
) -> dict[str, Any]:
    """
    Re-check campaign budget live on Content Rewards and submit the YouTube Shorts link
    within the 30-minute rule using the persistent Content Rewards Playwright profile.
    """
    within_window, elapsed_min = check_within_submission_window(uploaded_at_iso)
    if not within_window:
        return {
            "submitted": False,
            "budget_ok": True,
            "status": "missed_30m_window",
            "detail": f"Elapsed {elapsed_min} min exceeds {settings.cr_submit_deadline_minutes}-min rule.",
        }

    if not campaign_url or not campaign_url.startswith(("http://", "https://")):
        return {
            "submitted": False,
            "budget_ok": True,
            "status": "missing_campaign_url",
            "detail": "Campaign platform_url is empty; submit manually.",
        }

    profile_dir = settings.cr_session_dir
    profile_dir.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=settings.playwright_headless,
            viewport={"width": 1366, "height": 900},
            args=["--disable-blink-features=AutomationControlled"],
            ignore_default_args=["--enable-automation"],
        )
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(campaign_url, wait_until="domcontentloaded", timeout=45_000)
            await page.wait_for_timeout(3000)

            body_text = await page.inner_text("body")
            lower = body_text.lower()

            # 1. Live budget re-check before submitting
            if "budget exhausted" in lower or "campaign ended" in lower or "100% paid" in lower:
                return {
                    "submitted": False,
                    "budget_ok": False,
                    "status": "budget_exhausted",
                    "detail": "Live check shows campaign budget is exhausted or ended.",
                }

            pct_match = PCT_RE.search(body_text)
            if pct_match and "paid" in lower:
                paid_pct = float(pct_match.group(1))
                remaining_pct = max(0.0, 100.0 - paid_pct)
                if remaining_pct < 3.0:
                    return {
                        "submitted": False,
                        "budget_ok": False,
                        "status": "budget_low",
                        "detail": f"Remaining budget only {remaining_pct:.1f}%.",
                    }

            money_matches = MONEY_RE.findall(body_text)
            amounts = [_parse_money(n, s) for n, s in money_matches]
            if amounts and max(amounts) < 10.0:
                return {
                    "submitted": False,
                    "budget_ok": False,
                    "status": "budget_exhausted",
                    "detail": "Remaining budget appears below $10.",
                }

            # 2. Open submission modal / form
            open_btn = page.locator(
                "button:has-text('Submit Clip'), button:has-text('Submit Video'), button:has-text('Submit'), a:has-text('Submit'), button:has-text('Add submission')"
            ).first
            if await open_btn.is_visible(timeout=8000):
                await open_btn.click()
                await page.wait_for_timeout(2000)

            # 2b. If modal asks to select platform (YouTube vs TikTok), click the matching platform tab/button
            is_tiktok_url = "tiktok.com" in (youtube_url or "").lower()
            plat_choice = "TikTok" if is_tiktok_url else "YouTube"
            try:
                plat_btn = page.locator(
                    f"[role='dialog'] button:has-text('{plat_choice}'), "
                    f"[role='dialog'] [role='tab']:has-text('{plat_choice}'), "
                    f"[role='dialog'] label:has-text('{plat_choice}')"
                ).first
                if await plat_btn.is_visible(timeout=1500):
                    await plat_btn.click()
                    await page.wait_for_timeout(500)
            except Exception:
                pass

            # 3. Fill YouTube Shorts or TikTok link input (broad fallback for modal text inputs)
            url_input = page.locator(
                "input[type='url'], "
                "input[placeholder*='tiktok' i], "
                "input[placeholder*='youtube' i], "
                "input[placeholder*='shorts' i], "
                "input[placeholder*='link' i], "
                "input[placeholder*='url' i], "
                "input[placeholder*='http' i], "
                "[role='dialog'] input[type='text'], "
                "[role='dialog'] input:not([type='hidden']):not([type='checkbox']):not([type='radio'])"
            ).first
            await url_input.wait_for(state="visible", timeout=15_000)
            await url_input.fill(youtube_url)
            await page.wait_for_timeout(1200)

            # 4. Click final enabled confirm/submit button inside the dialog (or page)
            confirm_btn = page.locator(
                "[role='dialog'] button[type='submit']:not([disabled]), "
                "[role='dialog'] button:has-text('Submit'):not([disabled]), "
                "[role='dialog'] button:has-text('Confirm'):not([disabled]), "
                "button[type='submit']:not([disabled]), "
                "button:has-text('Submit Clip'):not([disabled]), "
                "button:has-text('Submit Video'):not([disabled])"
            ).last
            await confirm_btn.wait_for(state="visible", timeout=12_000)
            await confirm_btn.click(timeout=15_000)
            await page.wait_for_timeout(3000)

            return {
                "submitted": True,
                "budget_ok": True,
                "status": "submitted",
                "detail": f"Submitted within {elapsed_min} min of upload.",
            }
        finally:
            await context.close()
