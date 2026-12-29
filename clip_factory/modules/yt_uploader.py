from __future__ import annotations

import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from playwright.async_api import async_playwright

from config import settings


YT_URL_RE = re.compile(r"https?://(?:youtu\.be/|www\.youtube\.com/(?:shorts/|watch\?v=))[a-zA-Z0-9_-]+")


def parse_proxy_config(proxy_url: str | None) -> dict[str, str] | None:
    """Parse http://user:pass@host:port or socks5://host:port into Playwright proxy dict."""
    if not proxy_url or not proxy_url.strip():
        return None
    parsed = urlparse(proxy_url.strip())
    if not parsed.scheme or not parsed.hostname:
        return None
    server = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        server += f":{parsed.port}"
    cfg: dict[str, str] = {"server": server}
    if parsed.username:
        cfg["username"] = parsed.username
    if parsed.password:
        cfg["password"] = parsed.password
    return cfg


async def _human_pause(min_ms: int = 700, max_ms: int = 1800) -> int:
    return random.randint(min_ms, max_ms)


def _find_system_chrome_exe() -> Path | None:
    """Locate full installed Google Chrome executable (for clean logins & Chrome Web Store extensions)."""
    for cmd in ("chrome", "google-chrome"):
        found = shutil.which(cmd)
        if found:
            return Path(found)
    for p in (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe",
    ):
        if p.exists():
            return p
    return None


def _has_system_chrome() -> bool:
    """Return True if full Google Chrome is installed (required for Chrome Web Store extension installs)."""
    return _find_system_chrome_exe() is not None


def _us_browser_context_options(
    profile_dir: Path,
    *,
    headless: bool,
    proxy_cfg: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Build Playwright persistent context options configured with US timezone, locale,
    geolocation, WebRTC leak protection, and full Chrome extension support (Chrome Web Store enabled).
    """
    opts: dict[str, Any] = {
        "user_data_dir": str(profile_dir),
        "headless": headless,
        "viewport": {"width": 1366, "height": 900},
        "locale": settings.browser_locale,
        "timezone_id": settings.browser_timezone_id,
        "geolocation": {
            "latitude": settings.browser_geo_latitude,
            "longitude": settings.browser_geo_longitude,
            "accuracy": 25.0,
        },
        "permissions": ["geolocation"],
        "extra_http_headers": {
            "Accept-Language": f"{settings.browser_locale},en;q=0.9",
        },
        "args": [
            "--disable-blink-features=AutomationControlled",
            f"--lang={settings.browser_locale}",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            "--enforce-webrtc-ip-permission-check",
        ],
        "ignore_default_args": [
            "--enable-automation",
            "--disable-extensions",
            "--disable-component-extensions-with-background-pages",
            "--disable-default-apps",
            "--disable-background-networking",
            "--disable-component-update",
        ],
    }
    if _has_system_chrome():
        opts["channel"] = "chrome"
    if proxy_cfg:
        opts["proxy"] = proxy_cfg
    return opts


async def _apply_us_stealth_init_script(context) -> None:
    """Reinforce US browser identity (en-US languages, hide webdriver) on every page in the context."""
    await context.add_init_script(
        """() => {
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
            Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
            Object.defineProperty(navigator, 'language', { get: () => 'en-US' });
        }"""
    )


async def upload_short_to_youtube(
    *,
    profile_dir: str | Path,
    video_path: str | Path,
    title: str,
    description: str,
    proxy_url: str | None = None,
) -> str:
    """
    Upload a 9:16 Short via YouTube Studio using an isolated persistent Chromium profile.
    STRICTLY NO YouTube Data API. Returns the published YouTube URL.
    """
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Rendered clip not found: {vpath}")

    pdir = Path(profile_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    proxy_cfg = parse_proxy_config(proxy_url)

    async with async_playwright() as p:
        launch_kwargs = _us_browser_context_options(
            pdir,
            headless=settings.playwright_headless,
            proxy_cfg=proxy_cfg,
        )

        context = await p.chromium.launch_persistent_context(**launch_kwargs)
        await _apply_us_stealth_init_script(context)
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto("https://studio.youtube.com/", wait_until="domcontentloaded", timeout=60_000)
            await page.wait_for_timeout(await _human_pause(2500, 4000))

            if "accounts.google.com" in page.url:
                raise RuntimeError(
                    f"Channel profile {pdir.name} is not logged into YouTube Studio. "
                    "Open the channel browser from the Channels tab and sign in first."
                )

            # Dismiss any first-time YouTube Studio welcome / promo popups if present
            for dismiss_sel in (
                "ytcp-button#dismiss-button",
                "button[aria-label='Close']",
                "ytcp-button:has-text('Continue')",
                "ytcp-button:has-text('Got it')",
            ):
                try:
                    d_btn = page.locator(dismiss_sel).first
                    if await d_btn.is_visible(timeout=1500):
                        await d_btn.click()
                        await page.wait_for_timeout(500)
                except Exception:
                    pass

            # Click Create -> Upload videos (with fallback to direct #upload-icon)
            create_btn = page.locator(
                "#create-icon, ytcp-button#create-icon, button[aria-label='Create'], ytcp-button:has-text('Create'), #upload-icon"
            ).first
            await create_btn.wait_for(state="visible", timeout=25_000)
            await create_btn.click(timeout=20_000)
            await page.wait_for_timeout(await _human_pause())

            upload_item = page.locator("tp-yt-paper-item#text-item-0, tp-yt-paper-item:has-text('Upload videos')").first
            if await upload_item.is_visible(timeout=5000):
                await upload_item.click(timeout=15_000)
                await page.wait_for_timeout(await _human_pause())

            # Attach MP4 file
            file_input = page.locator("input[type='file'][name='Filedata'], input[type='file']").first
            await file_input.set_input_files(str(vpath))
            await page.wait_for_timeout(await _human_pause(3000, 4500))

            # Fill Title (first #textbox) and Description (second #textbox)
            textboxes = page.locator("ytcp-social-suggestions-textbox #textbox")
            title_box = textboxes.nth(0)
            await title_box.wait_for(state="visible", timeout=30_000)
            await title_box.click()
            await page.keyboard.press("Control+A")
            await page.keyboard.type(title[:99], delay=random.randint(15, 35))
            await page.wait_for_timeout(await _human_pause())

            if description:
                desc_box = textboxes.nth(1)
                await desc_box.click()
                await page.keyboard.press("Control+A")
                await page.keyboard.type(description[:4900], delay=random.randint(8, 20))
                await page.wait_for_timeout(await _human_pause())

            # Mark "No, it's not made for kids"
            not_for_kids = page.locator("tp-yt-paper-radio-button[name='VIDEO_MADE_FOR_KIDS_NOT_MFK']").first
            if await not_for_kids.is_visible(timeout=5000):
                await not_for_kids.click()
                await page.wait_for_timeout(await _human_pause())

            # Grab the generated video URL from the right-hand preview card
            yt_url = ""
            link_locator = page.locator("a.style-scope.ytcp-video-info, a[href*='youtu.be'], a[href*='youtube.com/shorts']").first
            try:
                href = await link_locator.get_attribute("href", timeout=10_000)
                if href and YT_URL_RE.search(href):
                    yt_url = href.strip()
            except Exception:
                pass

            # Click Next 3 times (Details -> Video elements -> Checks -> Visibility)
            for _ in range(3):
                next_btn = page.locator("#next-button").first
                await next_btn.click(timeout=15_000)
                await page.wait_for_timeout(await _human_pause(1000, 2000))

            # Select Public visibility
            public_radio = page.locator("tp-yt-paper-radio-button[name='PUBLIC']").first
            await public_radio.click(timeout=15_000)
            await page.wait_for_timeout(await _human_pause())

            # Re-capture URL if not found earlier
            if not yt_url:
                body_text = await page.content()
                m = YT_URL_RE.search(body_text)
                if m:
                    yt_url = m.group(0)

            # Wait for YouTube Studio to finish uploading 100% BEFORE clicking Publish & before closing tab!
            # Recursively pierces Polymer/Lit Shadow DOM roots so we never miss "Uploading XX%" progress text.
            async def _read_studio_status_text() -> str:
                try:
                    return await page.evaluate(
                        """() => {
                            const out = [];
                            const selectors = [
                                'ytcp-video-upload-progress',
                                '.progress-label',
                                '[class*="progress-label"]',
                                'ytcp-uploads-still-processing-dialog',
                                'ytcp-video-share-dialog',
                                'ytcp-uploads-dialog #dialog-title',
                                'ytcp-uploads-dialog .footer',
                            ];
                            function walk(root) {
                                if (!root) return;
                                for (const sel of selectors) {
                                    try {
                                        root.querySelectorAll(sel).forEach(el => {
                                            const t = (el.innerText || el.textContent || '').trim();
                                            if (t) out.push(t);
                                        });
                                    } catch (e) {}
                                }
                                const all = root.querySelectorAll ? root.querySelectorAll('*') : [];
                                for (const el of all) {
                                    if (el.shadowRoot) walk(el.shadowRoot);
                                }
                            }
                            walk(document);
                            return Array.from(new Set(out)).join(' | ');
                        }"""
                    )
                except Exception:
                    return ""

            async def _wait_until_upload_finished(max_wait_sec: int = 600, after_publish: bool = False) -> None:
                elapsed = 0
                saw_uploading = False
                while elapsed < max_wait_sec:
                    status_txt = await _read_studio_status_text()
                    low = status_txt.lower()
                    still_uploading = any(
                        k in low
                        for k in ("uploading", "% uploaded", "left", "still uploading")
                    ) and not any(
                        done_k in low
                        for done_k in ("upload complete", "checks complete", "finished processing", "video published")
                    )
                    if still_uploading:
                        saw_uploading = True
                        await page.wait_for_timeout(2000)
                        elapsed += 2
                        continue

                    done_markers = (
                        "video published",
                        "share a link",
                        "video set to public",
                        "upload complete",
                        "finished processing",
                        "checks complete",
                        "processing will begin",
                        "processing hd",
                        "processing sd",
                    )
                    if any(k in low for k in done_markers):
                        # After publish, give Studio 4s extra to finalize network request before closing
                        if after_publish:
                            await page.wait_for_timeout(4000)
                        break

                    # If we saw active uploading earlier and it vanished, wait 4s more to confirm completion
                    if saw_uploading and elapsed >= 6:
                        await page.wait_for_timeout(4000)
                        break
                    # Never bail out too early after Publish (give YouTube Studio time to show share dialog)
                    min_blind_wait = 12 if after_publish else 8
                    if elapsed >= min_blind_wait:
                        break
                    await page.wait_for_timeout(2000)
                    elapsed += 2

            # Wait for file upload to hit 100% before hitting Publish
            await _wait_until_upload_finished(max_wait_sec=600, after_publish=False)

            # Click Publish / Done (if #done-button is still hidden, advance any remaining #next-button step first)
            done_btn = page.locator("#done-button").first
            for _ in range(2):
                if await done_btn.is_visible(timeout=2000):
                    break
                next_btn = page.locator("#next-button").first
                if await next_btn.is_visible(timeout=1500):
                    await next_btn.click(timeout=10_000)
                    await page.wait_for_timeout(await _human_pause(1000, 1800))
                    pub = page.locator("tp-yt-paper-radio-button[name='PUBLIC']").first
                    if await pub.is_visible(timeout=2500):
                        await pub.click(timeout=10_000)
                        await page.wait_for_timeout(await _human_pause(600, 1200))

            await done_btn.wait_for(state="visible", timeout=20_000)
            await done_btn.click(timeout=15_000)
            await page.wait_for_timeout(await _human_pause(3000, 5000))

            # Double-check after Publish: NEVER close browser if Studio says "Still uploading..." or "Uploading XX%"
            await _wait_until_upload_finished(max_wait_sec=600, after_publish=True)
            await page.wait_for_timeout(3000)

            # Final attempts to read published URL from confirmation dialog, raw HTML, or Studio Content list
            if not yt_url:
                dialog_link = page.locator("#share-url, a[href*='youtu.be'], a[href*='youtube.com/shorts'], a[href*='youtube.com/watch']").first
                try:
                    yt_url = (await dialog_link.get_attribute("href", timeout=5000)) or ""
                except Exception:
                    pass
            if not yt_url:
                try:
                    m_html = YT_URL_RE.search(await page.content())
                    if m_html:
                        yt_url = m_html.group(0)
                except Exception:
                    pass
            if not yt_url:
                # Fallback: read newest Short/Video ID directly from YouTube Studio Content list (never re-uploads!)
                try:
                    await page.goto("https://studio.youtube.com/", wait_until="domcontentloaded", timeout=25_000)
                    await page.wait_for_timeout(2500)
                    vid_id = await page.evaluate(
                        """() => {
                            const links = Array.from(document.querySelectorAll('a[href*="/video/"]'));
                            for (const a of links) {
                                const m = (a.getAttribute('href') || '').match(/\\/video\\/([A-Za-z0-9_-]{11})/);
                                if (m) return m[1];
                            }
                            return '';
                        }"""
                    )
                    if vid_id:
                        yt_url = f"https://youtube.com/shorts/{vid_id}"
                except Exception:
                    pass

            if not yt_url:
                raise RuntimeError("Upload completed in Studio, but could not extract published YouTube URL.")

            return yt_url
        finally:
            await context.close()


async def open_channel_login_browser(profile_dir: str | Path, proxy_url: str | None = None) -> None:
    """
    Launch an isolated interactive browser for a specific channel so the user can log in cleanly.
    Uses genuine Chrome directly (zero Playwright CDP / zero --no-sandbox) so Google Sign-In
    (accounts.google.com) never hangs or blocks, and Chrome Web Store extensions install cleanly.
    """
    pdir = Path(profile_dir).resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    proxy_cfg = parse_proxy_config(proxy_url)

    chrome_exe = _find_system_chrome_exe()
    if chrome_exe is not None:
        cmd = [
            str(chrome_exe),
            f"--user-data-dir={pdir}",
            f"--lang={settings.browser_locale}",
            "--no-first-run",
            "--no-default-browser-check",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            "--enforce-webrtc-ip-permission-check",
        ]
        if proxy_cfg and proxy_cfg.get("server"):
            cmd.append(f"--proxy-server={proxy_cfg['server']}")
        cmd.append("https://studio.youtube.com/")
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return

    async with async_playwright() as p:
        launch_kwargs = _us_browser_context_options(
            pdir,
            headless=False,
            proxy_cfg=proxy_cfg,
        )

        context = await p.chromium.launch_persistent_context(**launch_kwargs)
        await _apply_us_stealth_init_script(context)
        page = context.pages[0] if context.pages else await context.new_page()
        await page.goto("https://studio.youtube.com/", wait_until="domcontentloaded", timeout=60_000)
        await page.wait_for_event("close", timeout=0)
        await context.close()
