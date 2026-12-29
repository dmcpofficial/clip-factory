from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path
from typing import Any

import httpx
from playwright.async_api import async_playwright

from config import settings
from modules.yt_uploader import (
    _apply_us_stealth_init_script,
    _find_system_chrome_exe,
    _us_browser_context_options,
    parse_proxy_config,
)


TIKTOK_URL_RE = re.compile(r"https?://(?:www\.)?tiktok\.com/@[^/\s\"']+/video/\d+")
URBAN_VPN_EXT_ID = "eppiocemhmnlbhjplcgkofciiegomcon"
URBAN_VPN_CWS_URL = f"https://chromewebstore.google.com/detail/urban-vpn-proxy/{URBAN_VPN_EXT_ID}"


def _find_urban_vpn_popup_url(profile_dir: Path) -> str | None:
    """Locate the installed Urban VPN extension popup URL inside this channel's Chrome profile."""
    ext_root = profile_dir / "Default" / "Extensions"
    if not ext_root.exists():
        return None

    # 1. Direct lookup by known Urban VPN Chrome Web Store ID
    known_dir = ext_root / URBAN_VPN_EXT_ID
    if known_dir.is_dir():
        for ver_dir in sorted(known_dir.iterdir(), reverse=True):
            mf = ver_dir / "manifest.json"
            if mf.exists():
                try:
                    data = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                    action = data.get("action") or data.get("browser_action") or {}
                    popup = str(action.get("default_popup") or "popup/index.html").lstrip("/")
                    return f"chrome-extension://{URBAN_VPN_EXT_ID}/{popup}"
                except Exception:
                    return f"chrome-extension://{URBAN_VPN_EXT_ID}/popup/index.html"

    # 2. Fallback scan for any installed VPN extension matching 'urban'
    for ext_dir in ext_root.iterdir():
        if not ext_dir.is_dir():
            continue
        for ver_dir in sorted(ext_dir.iterdir(), reverse=True):
            mf = ver_dir / "manifest.json"
            if not mf.exists():
                continue
            try:
                raw = mf.read_text(encoding="utf-8", errors="ignore")
                msg_file = ver_dir / "_locales" / "en" / "messages.json"
                msg_raw = msg_file.read_text(encoding="utf-8", errors="ignore") if msg_file.exists() else ""
                if "urban" in (raw + msg_raw).lower() and "vpn" in (raw + msg_raw).lower():
                    data = json.loads(raw)
                    action = data.get("action") or data.get("browser_action") or {}
                    popup = str(action.get("default_popup") or "popup/index.html").lstrip("/")
                    return f"chrome-extension://{ext_dir.name}/{popup}"
            except Exception:
                continue
    return None


async def _check_browser_ip_country(context) -> dict[str, Any]:
    """
    Verify outbound IP & country INSIDE the browser context (so Chrome VPN extensions like
    Urban VPN are included in the check). Never hits tiktok.com.
    """
    probe_page = await context.new_page()
    try:
        for url in ("https://ipwho.is/", "https://ipapi.co/json/"):
            try:
                await probe_page.goto(url, wait_until="domcontentloaded", timeout=12_000)
                txt = (await probe_page.inner_text("body")).strip()
                data = json.loads(txt)
                cc = str(data.get("country_code") or "").upper()
                if cc:
                    return {
                        "ok": True,
                        "ip": str(data.get("ip") or ""),
                        "country_code": cc,
                        "country": str(data.get("country") or data.get("country_name") or cc),
                        "city": str(data.get("city") or ""),
                        "is_us": cc == "US",
                    }
            except Exception:
                continue
        return {"ok": False, "ip": "", "country_code": "", "country": "Unknown", "city": "", "is_us": False}
    finally:
        try:
            await probe_page.close()
        except Exception:
            pass


async def _click_urban_vpn_connect_once(vpn_page, *, force_reconnect: bool = False) -> None:
    """Single clean pass on Urban VPN popup: dismiss consent -> select United States -> click .play-button."""
    # 1. Dismiss consent / agree screen if present
    for sel in (
        "button:has-text('Agree & Continue')",
        "button:has-text('Agree and Continue')",
        "button:has-text('Accept & Continue')",
        "button:has-text('Agree')",
        "button:has-text('Accept')",
        "button:has-text('Continue')",
        "button:has-text('Got it')",
    ):
        try:
            btn = vpn_page.locator(sel).first
            if await btn.is_visible(timeout=400):
                await btn.click()
                await vpn_page.wait_for_timeout(800)
        except Exception:
            pass

    play_btn = vpn_page.locator(".play-button").first
    if not await play_btn.is_visible(timeout=1200):
        return

    # 2. Optional stale-session reset on very first open if Urban VPN was left ON from prior session
    if force_reconnect:
        try:
            if await vpn_page.locator(".play-button--playing").first.is_visible(timeout=600):
                await play_btn.click()
                await vpn_page.wait_for_timeout(1800)
        except Exception:
            pass

    # 3. Select "United States" via Urban VPN's exact location selector if not already selected
    try:
        loc_input = vpn_page.locator(".location-selector-input__native, .location-selector input").first
        if await loc_input.is_visible(timeout=1200):
            cur_val = (await loc_input.input_value() or "").lower()
            if "united states" not in cur_val and "usa" not in cur_val:
                await loc_input.click()
                await vpn_page.wait_for_timeout(350)
                await loc_input.fill("United States")
                await vpn_page.wait_for_timeout(700)
                us_opt = vpn_page.locator(
                    ".location-view:has-text('United States'), .location-view__name:has-text('United States')"
                ).first
                if await us_opt.is_visible(timeout=1500):
                    await us_opt.click()
                    await vpn_page.wait_for_timeout(1200)
    except Exception:
        pass

    # 4. Click .play-button if not already playing or loading
    try:
        is_busy = await vpn_page.locator(".play-button--playing, .play-button--loading, .timer--active").first.is_visible(timeout=500)
        if not is_busy and await play_btn.is_visible(timeout=1000):
            await play_btn.click()
            await vpn_page.wait_for_timeout(1200)
    except Exception:
        pass


async def _try_auto_enable_urban_vpn(context, popup_url: str):
    """
    Open Urban VPN's extension popup in a helper tab, wait up to 12s for its 4.5MB Vue UI
    (.play-button) to mount, then select United States and click Connect.
    """
    vpn_page = await context.new_page()
    try:
        await vpn_page.goto(popup_url, wait_until="domcontentloaded", timeout=15_000)
        # Wait up to 12s for Urban VPN's Vue app (.play-button or consent button) to finish mounting
        try:
            await vpn_page.locator(".play-button, button:has-text('Agree'), button:has-text('Accept')").first.wait_for(
                state="visible", timeout=12_000
            )
        except Exception:
            pass
        await vpn_page.wait_for_timeout(600)
        await _click_urban_vpn_connect_once(vpn_page, force_reconnect=True)
    except Exception:
        pass
    return vpn_page


async def _show_vpn_gate_screen(page, ip_info: dict[str, Any], has_urban: bool) -> None:
    """Render a clean in-browser US VPN safety guard screen so TikTok never loads on a non-US IP."""
    loc = ", ".join(p for p in (ip_info.get("city"), ip_info.get("country_code") or ip_info.get("country")) if p) or "Unknown"
    ip = ip_info.get("ip") or "Checking..."
    install_html = (
        f'<p style="margin-top:14px"><a href="{URBAN_VPN_CWS_URL}" target="_blank" '
        f'style="color:#38bdf8;font-weight:700">Install Urban VPN from Chrome Web Store &rarr;</a></p>'
        if not has_urban
        else '<p style="margin-top:12px;color:#94a3b8;font-size:13px">Urban VPN is installed &mdash; switch it ON to <strong>United States (USA)</strong> (top-right puzzle/Urban VPN icon or helper tab).</p>'
    )
    html = f"""<!doctype html><html><body style="margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#020617;color:#e2e8f0;font-family:system-ui,sans-serif">
      <div style="max-width:520px;padding:32px;border-radius:18px;border:1px solid #b45309;background:#0f172a;text-align:center;box-shadow:0 20px 50px rgba(0,0,0,.5)">
        <div style="display:inline-block;padding:6px 14px;border-radius:999px;background:#451a03;border:1px solid #f59e0b;color:#fcd34d;font-size:12px;font-weight:800;letter-spacing:.06em;margin-bottom:14px">
          US VPN SAFETY GATE &bull; TIKTOK PAUSED
        </div>
        <h1 style="margin:0 0 10px;font-size:22px;color:#fff">Turn ON Urban VPN (United States)</h1>
        <p style="margin:0;font-size:14px;color:#cbd5e1;line-height:1.5">
          Detected non-US IP: <strong style="color:#fda4af">{loc} ({ip})</strong>.<br/>
          TikTok will <strong>NOT</strong> load until a US IP is confirmed.
        </p>
        {install_html}
        <div style="margin-top:18px;font-size:12px;color:#34d399;font-weight:600">
          Auto-checking IP every 3 seconds &mdash; TikTok Studio will open automatically once US IP is active...
        </div>
      </div>
    </body></html>"""
    try:
        await page.set_content(html, wait_until="domcontentloaded")
    except Exception:
        pass


async def _is_urban_vpn_connected_in_popup(vpn_page) -> bool:
    """Check Urban VPN 5.x's exact DOM classes (.play-button--playing / .timer--active) with zero web calls."""
    try:
        return bool(
            await vpn_page.evaluate(
                """() => {
                    if (document.querySelector('.play-button--loading')) return false;
                    if (document.querySelector('.play-button--playing')) return true;
                    if (document.querySelector('.timer--active')) return true;
                    const timerEl = document.querySelector('.connection-info__timer');
                    if (timerEl && /\\b\\d{2}:\\d{2}:\\d{2}\\b/.test(timerEl.innerText || '')) return true;
                    return false;
                }"""
            )
        )
    except Exception:
        return False


async def _ensure_us_vpn_before_tiktok(
    context,
    page,
    profile_dir: Path,
    *,
    interactive: bool = False,
    max_wait_sec: int = 90,
    has_proxy: bool = False,
) -> dict[str, Any]:
    """
    Clean 3-step Urban VPN startup before loading TikTok Studio (enforced for EVERY TikTok channel):
      1. Keep the main tab on an empty `about:blank` (ZERO external web requests before VPN is ready).
      2. Open the Urban VPN extension tab (`chrome-extension://.../popup/index.html`) directly and
         auto-select United States + Connect (or let the user toggle it ON and close the VPN tab).
      3. Once Urban VPN shows Connected (and >= 10s settle) or the user closes the VPN tab,
         return so the caller immediately opens `https://www.tiktok.com/tiktokstudio/upload`.
    """
    # Step 1: Show the localhost-only /tiktok-launch waiting screen on Tab 1
    # (ZERO external network requests before VPN is ready, plus "Open TikTok Studio Now" fallback button)
    launch_url = f"http://{settings.app_host}:{settings.app_port}/tiktok-launch"
    try:
        await page.goto(launch_url, wait_until="domcontentloaded", timeout=10_000)
    except Exception:
        try:
            if page.url != "about:blank":
                await page.goto("about:blank")
        except Exception:
            pass

    popup_url = _find_urban_vpn_popup_url(profile_dir)
    if not popup_url:
        if has_proxy:
            # Dedicated US Proxy URL is configured on this channel
            return {"ok": True, "via": "channel_proxy"}
        raise RuntimeError(
            f"Urban VPN extension is NOT installed in profile '{profile_dir.name}' (and no US Proxy URL is set). "
            "Blocked TikTok upload for safety — click 'Open TikTok Login' on Channels to install Urban VPN (United States) first."
        )

    # Step 2: Launch Urban VPN extension directly and attempt auto-connect to United States
    vpn_page = await _try_auto_enable_urban_vpn(context, popup_url)

    # Give Urban VPN at least 10 full seconds to start up & establish its US proxy tunnel
    # (unless the user manually turns it ON and closes the VPN tab to proceed immediately!)
    min_vpn_startup_sec = 10.0
    elapsed = 0.0
    last_retry_at = 0.0
    connected = False
    user_closed_vpn_tab = False
    while interactive or elapsed < max_wait_sec:
        if page.is_closed():
            raise RuntimeError("TikTok browser closed before Urban VPN finished connecting.")
        if "tiktok.com" in (page.url or "").lower():
            # User clicked "Open TikTok Studio Now" on /tiktok-launch -> proceed immediately!
            connected = True
            user_closed_vpn_tab = True
            break
        if vpn_page.is_closed():
            # User finished turning Urban VPN ON and closed the extension tab -> go to TikTok right away!
            connected = True
            user_closed_vpn_tab = True
            break
        if elapsed >= min_vpn_startup_sec and await _is_urban_vpn_connected_in_popup(vpn_page):
            connected = True
            break
        # If Urban VPN hasn't started connecting yet (e.g. slow Vue mount or consent screen), retry clicking Connect every ~4s
        if (elapsed - last_retry_at) >= 4.0 and not await _is_urban_vpn_connected_in_popup(vpn_page):
            last_retry_at = elapsed
            await _click_urban_vpn_connect_once(vpn_page, force_reconnect=False)
        await page.wait_for_timeout(1200)
        elapsed += 1.2

    if not connected:
        if not vpn_page.is_closed():
            try:
                await vpn_page.close()
            except Exception:
                pass
        raise RuntimeError(
            "Urban VPN did not connect within 90s. Blocked TikTok load for safety — turn ON Urban VPN (United States) and retry."
        )

    # Brief settle when user manually closed VPN tab, or full 10s settle for unattended auto-connect
    if user_closed_vpn_tab:
        await page.wait_for_timeout(1200)
    elif elapsed < min_vpn_startup_sec:
        await page.wait_for_timeout(int((min_vpn_startup_sec - elapsed) * 1000))
    else:
        await page.wait_for_timeout(1500)

    if not vpn_page.is_closed():
        try:
            await vpn_page.close()
        except Exception:
            pass
    return {"ok": True, "via": "urban_vpn"}


async def check_channel_ip_location(proxy_url: str | None = None) -> dict[str, Any]:
    """Check the live outbound IP & country (via channel proxy if set, else active system VPN/direct)."""
    proxy = (proxy_url or "").strip() or None
    via = "channel_proxy" if proxy else "system_vpn_or_direct"
    try:
        async with httpx.AsyncClient(proxy=proxy, timeout=10.0, follow_redirects=True) as client:
            resp = await client.get("https://ipwho.is/")
            resp.raise_for_status()
            data = resp.json()
            cc = str(data.get("country_code") or "").upper()
            return {
                "ok": bool(data.get("success", True)) and bool(cc),
                "ip": str(data.get("ip") or ""),
                "country_code": cc,
                "country": str(data.get("country") or "Unknown"),
                "city": str(data.get("city") or ""),
                "region": str(data.get("region") or ""),
                "is_us": cc == "US",
                "via": via,
            }
    except Exception as exc:
        return {
            "ok": False,
            "ip": "",
            "country_code": "",
            "country": "Check Failed",
            "city": "",
            "region": "",
            "is_us": False,
            "via": via,
            "error": str(exc)[:180],
        }


async def _human_pause(min_ms: int = 800, max_ms: int = 1800) -> int:
    return random.randint(min_ms, max_ms)


async def upload_short_to_tiktok(
    *,
    profile_dir: str | Path,
    video_path: str | Path,
    title: str,
    description: str,
    proxy_url: str | None = None,
) -> str:
    """
    Upload a 9:16 vertical video to TikTok Studio using an isolated persistent Chromium profile
    with US timezone/locale/geolocation/WebRTC protection. Waits until 100% uploaded before closing.
    """
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Rendered clip not found: {vpath}")

    pdir = Path(profile_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    proxy_cfg = parse_proxy_config(proxy_url)

    caption_text = f"{title.strip()}\n{description.strip()}".strip()[:2100]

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
            # HARD US VPN GATE: /tiktok-launch + Urban VPN (US) auto-connect before ever loading tiktok.com
            await _ensure_us_vpn_before_tiktok(
                context, page, pdir, interactive=False, max_wait_sec=90, has_proxy=bool(proxy_cfg)
            )
            if "tiktok.com/tiktokstudio/upload" not in (page.url or "").lower():
                await page.goto("https://www.tiktok.com/tiktokstudio/upload", wait_until="domcontentloaded", timeout=60_000)
            else:
                await page.wait_for_load_state("domcontentloaded", timeout=30_000)
            await page.wait_for_timeout(await _human_pause(3000, 4500))

            if "/login" in page.url.lower():
                raise RuntimeError(
                    f"Channel profile {pdir.name} is not logged into TikTok. "
                    "Open the TikTok Login Browser from the Channels tab and sign in first."
                )

            # Attach MP4 file
            file_input = page.locator("input[type='file'][accept*='video'], input[type='file']").first
            await file_input.set_input_files(str(vpath))
            await page.wait_for_timeout(await _human_pause(3000, 4500))

            # 1. Auto-fill Description IMMEDIATELY while the video uploads (replaces default filename like "clip_59")
            editor = page.locator(
                "[contenteditable='true'][role='combobox'], "
                ".public-DraftEditor-content[contenteditable='true'], "
                "div.caption-editor [contenteditable='true'], "
                "div[contenteditable='true']"
            ).first
            try:
                await editor.wait_for(state="visible", timeout=25_000)
                await editor.click()
                await page.wait_for_timeout(300)
                await page.keyboard.press("Control+A")
                await page.keyboard.press("Backspace")
                await page.wait_for_timeout(200)
                # insert_text pastes cleanly in DraftJS/Lexical without hashtag autocomplete hijacking words
                await page.keyboard.insert_text(caption_text)
                await page.wait_for_timeout(400)
                await page.keyboard.press("Escape")
                # Fallback if DraftJS ignored insert_text and still shows default stem
                cur_txt = (await editor.inner_text()).strip()
                if not cur_txt or cur_txt == vpath.stem:
                    await editor.click()
                    await page.keyboard.press("Control+A")
                    await page.keyboard.press("Backspace")
                    await page.keyboard.type(caption_text, delay=random.randint(8, 18))
                    await page.keyboard.press("Escape")
                await page.wait_for_timeout(await _human_pause(600, 1200))
            except Exception:
                pass

            # 2. Auto-fill Location (US target, e.g. "New York, United States")
            loc_target = (settings.tiktok_default_location or "").strip()
            if loc_target:
                try:
                    loc_input = page.locator(
                        "input[placeholder*='Search locations' i], "
                        "input[placeholder*='location' i], "
                        "[data-e2e*='location' i] input"
                    ).first
                    if await loc_input.is_visible(timeout=5000):
                        await loc_input.scroll_into_view_if_needed()
                        await loc_input.click()
                        await page.wait_for_timeout(300)
                        await loc_input.fill(loc_target)
                        await page.wait_for_timeout(2000)
                        # Click the top matching US location item in TikTok's dropdown
                        loc_option = page.locator(
                            "[role='option'], "
                            "[role='listbox'] li, "
                            "[class*='location' i] [class*='item' i], "
                            "div[class*='dropdown' i] div:has-text('New York'), "
                            "div[class*='popover' i] div:has-text('United States')"
                        ).first
                        if await loc_option.is_visible(timeout=4000):
                            await loc_option.click()
                            await page.wait_for_timeout(await _human_pause(500, 900))
                except Exception:
                    pass

            # 3. Wait for TikTok video upload to finish 100% AND Post button to be enabled (up to 10 min)
            post_btn = page.locator(
                "button[data-e2e='post_video_button'], button:has-text('Post')"
            ).last
            elapsed = 0
            while elapsed < 600:
                try:
                    txt = await page.inner_text("body")
                except Exception:
                    txt = ""
                low = txt.lower()
                still_uploading = ("uploading..." in low) or ("seconds left" in low) or ("minutes left" in low)
                if not still_uploading and ("uploaded" in low or "replace" in low or elapsed >= 12):
                    try:
                        if await post_btn.is_visible(timeout=1000) and await post_btn.is_enabled():
                            break
                    except Exception:
                        pass
                await page.wait_for_timeout(2000)
                elapsed += 2

            # 4. Scroll to Post button and publish
            await post_btn.scroll_into_view_if_needed()
            await post_btn.click(timeout=20_000)
            await page.wait_for_timeout(await _human_pause(4000, 6000))

            # Confirm modal if TikTok asks "Post now?"
            confirm_post = page.locator("button:has-text('Post now'), button:has-text('Continue to post')").first
            try:
                if await confirm_post.is_visible(timeout=4000):
                    await confirm_post.click()
                    await page.wait_for_timeout(4000)
            except Exception:
                pass

            # Wait for post confirmation so we never close tab mid-upload
            await page.wait_for_timeout(5000)

            # Extract the REAL published TikTok post URL (https://www.tiktok.com/@user/video/<id>)
            # 1) Check current page HTML / links immediately after posting
            html = await page.content()
            m = TIKTOK_URL_RE.search(html)
            if m:
                return m.group(0)

            # 2) Navigate to TikTok Studio Posts list and grab the newest post's /video/<id> URL
            try:
                if "tiktokstudio/content" not in (page.url or "").lower():
                    await page.goto("https://www.tiktok.com/tiktokstudio/content", wait_until="domcontentloaded", timeout=30_000)
                for _attempt in range(5):
                    await page.wait_for_timeout(3000)
                    found_url = await page.evaluate(
                        """() => {
                            const anchors = Array.from(document.querySelectorAll('a[href*="/video/"]'));
                            for (const a of anchors) {
                                const h = a.href || '';
                                if (/tiktok\\.com\\/@[^/]+\\/video\\/\\d+/.test(h)) return h.split('?')[0];
                            }
                            const html = document.documentElement.innerHTML || '';
                            const m = html.match(/https?:\\/\\/(?:www\\.)?tiktok\\.com\\/@[^/\\s"'<>]+\\/video\\/\\d+/);
                            return m ? m[0] : '';
                        }"""
                    )
                    if found_url:
                        return str(found_url)
                    # Also check if a bare video ID appears in TikTok Studio row links (/tiktokstudio/post/<id> or data-id)
                    vid_and_handle = await page.evaluate(
                        """() => {
                            const html = document.documentElement.innerHTML || '';
                            const hMatch = html.match(/"uniqueId"\\s*:\\s*"([^"]+)"/) || html.match(/tiktok\\.com\\/@([A-Za-z0-9._]+)/);
                            const vMatch = html.match(/\\/video\\/(\\d{15,22})/) || html.match(/"itemId"\\s*:\\s*"(\\d{15,22})"/);
                            if (hMatch && vMatch) return `https://www.tiktok.com/@${hMatch[1]}/video/${vMatch[1]}`;
                            return '';
                        }"""
                    )
                    if vid_and_handle:
                        return str(vid_and_handle)
            except Exception:
                pass

            return "https://www.tiktok.com/tiktokstudio/content"
        finally:
            await context.close()


async def open_tiktok_login_browser(profile_dir: str | Path, proxy_url: str | None = None) -> None:
    """
    Launch an isolated US-configured Chrome window for a TikTok channel:
      - If Urban VPN is already installed in this profile: launches Chrome via Playwright,
        AUTO-turns ON Urban VPN (United States), waits 10s until connected, AUTO-closes the
        Urban VPN tab, and opens https://www.tiktok.com/tiktokstudio/upload automatically!
      - If Urban VPN is NOT installed yet in this profile: opens pure Chrome on /tiktok-launch
        + the Urban VPN Chrome Web Store page so the user can 1-click Add to Chrome first.
    """
    pdir = Path(profile_dir).resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    proxy_cfg = parse_proxy_config(proxy_url)

    popup_url = _find_urban_vpn_popup_url(pdir)
    if not popup_url:
        # Urban VPN not installed yet in this profile -> open Chrome Web Store install tab + handoff tab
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
            cmd.append(f"http://{settings.app_host}:{settings.app_port}/tiktok-launch")
            cmd.append(URBAN_VPN_CWS_URL)
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return

    # Urban VPN IS installed -> auto-turn ON (United States), wait >=10s, auto-close VPN tab, open TikTok Studio!
    async with async_playwright() as p:
        launch_kwargs = _us_browser_context_options(
            pdir,
            headless=False,
            proxy_cfg=proxy_cfg,
        )
        context = await p.chromium.launch_persistent_context(**launch_kwargs)
        await _apply_us_stealth_init_script(context)
        page = context.pages[0] if context.pages else await context.new_page()
        try:
            await _ensure_us_vpn_before_tiktok(
                context, page, pdir, interactive=True, has_proxy=bool(proxy_cfg)
            )
            if not page.is_closed():
                if "tiktok.com/tiktokstudio/upload" not in (page.url or "").lower():
                    await page.goto("https://www.tiktok.com/tiktokstudio/upload", wait_until="domcontentloaded", timeout=60_000)
                await page.wait_for_event("close", timeout=0)
        except Exception:
            pass
        await context.close()
