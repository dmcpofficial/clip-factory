from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from fastapi import APIRouter, BackgroundTasks, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from config import detect_video_encoder, settings
from db.database import (
    fetch_all_dicts,
    fetch_one_dict,
    get_channel_uploads_today,
    get_db,
    get_sync_db,
    log_job,
    safe_json_loads,
)
from modules.account_profile import load_account_profile, save_account_profile
from modules.ai_planner import regenerate_clip_metadata
from modules.campaign_hunter import (
    CRLoginRequiredError,
    get_cr_session_status,
    open_hunter_login_session,
    scan_content_rewards,
    scrape_campaign_url,
)
from modules.channel_presets import get_channel_preset, list_channel_presets
from modules.growth_presets import (
    CONTENT_PRESETS,
    MODE_PROFILES,
    MOOD_PROFILES,
    list_mode_choices,
    list_mood_choices,
    list_preset_choices,
    resolve_mode_profile,
    resolve_mood_profile,
    resolve_preset_profile,
)
from modules.doc_parser import audit_campaign_with_gemini, compute_clip_compliance, parse_campaign_doc
from modules.downloader import download_brand_assets, extract_media_id, find_campaign_folder_assets
from modules.sample_analyzer import analyze_sample_video
from modules.storage_cleaner import clean_raw_downloads, get_storage_stats
from modules.storage_manager import (
    clean_playwright_caches,
    clean_raw_sources,
    clean_rejected_failed_clips,
    clean_temp_and_orphans,
    clean_uploaded_clips,
    delete_single_file,
    get_quick_disk_summary,
    get_storage_settings,
    invalidate_storage_cache,
    save_storage_settings,
    scan_storage,
)
from modules.subtitle_builder import format_words_for_editor, parse_edited_subtitle_lines
from modules.system_monitor import get_system_metrics
from modules.tiktok_uploader import _find_urban_vpn_popup_url, check_channel_ip_location, open_tiktok_login_browser
from modules.video_renderer import fast_reburn_clip
from modules.yt_uploader import open_channel_login_browser
from workers.render_worker import render_worker
from workers.upload_worker import upload_worker


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter()


@router.get("/favicon.ico", include_in_schema=False)
async def favicon():
    ico_path = STATIC_DIR / "favicon.ico"
    if not ico_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found")
    return FileResponse(str(ico_path), media_type="image/x-icon")

# Holds unconfirmed 1-URL analyzer previews in memory until user clicks "Proceed" or "Cancel"
PENDING_ANALYSES: dict[str, dict[str, Any]] = {}


def _get_review_pending_count() -> int:
    try:
        conn = get_sync_db()
        try:
            row = conn.execute("SELECT COUNT(*) FROM clips WHERE status = 'ready_for_review'").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()
    except Exception:
        return 0


def _base_context(request: Request, active_tab: str) -> dict[str, Any]:
    return {
        "request": request,
        "active_tab": active_tab,
        "render_status": render_worker.status_dict(),
        "upload_status": upload_worker.status_dict(),
        "gemini_configured": bool(settings.gemini_api_key),
        "review_pending_count": _get_review_pending_count(),
        "disk_summary": get_quick_disk_summary(),
        "sys_metrics": get_system_metrics(),
    }


@router.get("/", response_class=HTMLResponse)
async def home():
    return RedirectResponse(url="/campaigns", status_code=302)


# ---------------------------------------------------------------------------
# CAMPAIGNS TAB
# ---------------------------------------------------------------------------
@router.get("/campaigns", response_class=HTMLResponse)
async def campaigns_page(
    request: Request,
    analysis_id: str | None = None,
    error: str | None = None,
    login_required: int = 0,
):
    async with get_db() as db:
        campaigns = await fetch_all_dicts(
            db,
            "SELECT * FROM campaigns WHERE external_id IS NULL OR external_id != 'manual_freestyle' ORDER BY id DESC",
        )
        for c in campaigns:
            c["rules"] = safe_json_loads(c.get("rules_json"), {})
            c["source_media_urls"] = safe_json_loads(c.get("source_media_urls_json"), [])
            c["platforms"] = safe_json_loads(c.get("platforms_json"), ["youtube_shorts"])
            c["allowed_platforms"] = safe_json_loads(c.get("allowed_platforms"), [])
            if not c["allowed_platforms"] and c["platforms"]:
                fallback_plats: list[str] = []
                if any("youtube" in str(p).lower() for p in c["platforms"]):
                    fallback_plats.append("YouTube")
                if any("tiktok" in str(p).lower() for p in c["platforms"]):
                    fallback_plats.append("TikTok")
                c["allowed_platforms"] = fallback_plats
            c["platform_payouts"] = safe_json_loads(c.get("platform_payouts_json"), {})
            src_rows = await fetch_all_dicts(
                db,
                "SELECT id, source_url, status, title, local_path, error_message FROM source_videos WHERE campaign_id = ? ORDER BY id DESC",
                (c["id"],),
            )
            for sv in src_rows:
                lp = sv.get("local_path") or ""
                try:
                    sv["file_size_mb"] = round(Path(lp).stat().st_size / 1048576.0, 1) if lp and Path(lp).exists() else None
                except Exception:
                    sv["file_size_mb"] = None
            c["source_videos"] = src_rows
            # Check downloaded campaign brand logos/watermarks & photos (from brand_camp_<id> or Drive Content Vault)
            brand_assets = find_campaign_folder_assets(None, campaign_id=c["id"])
            if not brand_assets.get("logo_path"):
                for sv in src_rows:
                    if sv.get("local_path"):
                        sv_assets = find_campaign_folder_assets(sv["local_path"], campaign_id=c["id"])
                        if sv_assets.get("logo_path") or sv_assets.get("photo_paths"):
                            brand_assets = sv_assets
                            break
            c["brand_assets"] = brand_assets

        ready_kpi = await fetch_one_dict(db, "SELECT COUNT(*) AS cnt FROM clips WHERE status = 'ready_for_review'")
        uploaded_today_kpi = await fetch_one_dict(
            db, "SELECT COUNT(*) AS cnt FROM clips WHERE status IN ('uploaded', 'submitted') AND date(uploaded_at) = date('now')"
        )
        manual_sub_kpi = await fetch_one_dict(
            db, "SELECT COUNT(*) AS cnt FROM clips WHERE status = 'uploaded' AND youtube_url != ''"
        )
        submitted_kpi = await fetch_one_dict(db, "SELECT COUNT(*) AS cnt FROM clips WHERE status = 'submitted'")

    ctx = _base_context(request, "campaigns")
    ctx["campaigns"] = campaigns
    ctx["settings"] = settings
    ctx["cr_session"] = get_cr_session_status()
    ctx["account_profile"] = load_account_profile()
    ctx["kpis"] = {
        "ready": int(ready_kpi["cnt"]) if ready_kpi else 0,
        "uploaded_today": int(uploaded_today_kpi["cnt"]) if uploaded_today_kpi else 0,
        "pending_submit": int(manual_sub_kpi["cnt"]) if manual_sub_kpi else 0,
        "submitted": int(submitted_kpi["cnt"]) if submitted_kpi else 0,
    }
    ctx["analysis_id"] = analysis_id
    ctx["pending_analysis"] = PENDING_ANALYSES.get(analysis_id) if analysis_id else None
    ctx["analyzer_error"] = error
    ctx["login_required"] = bool(login_required)
    return templates.TemplateResponse(request, "campaigns.html", ctx)


@router.post("/api/account-profile")
async def update_account_profile(
    max_followers: int = Form(99),
    account_age_days: int = Form(7),
    existing_posts: int = Form(3),
    allow_dedicated_fan_page: str = Form("0"),
    allow_analytics_recording: str = Form("1"),
):
    saved = save_account_profile({
        "max_followers": max_followers,
        "account_age_days": account_age_days,
        "existing_posts": existing_posts,
        "allow_dedicated_fan_page": allow_dedicated_fan_page in ("1", "true", "on"),
        "allow_analytics_recording": allow_analytics_recording in ("1", "true", "on"),
    })
    await log_job(
        "web",
        "account_profile",
        f"Updated Account Profile: max_followers={saved['max_followers']}, age={saved['account_age_days']}d, fan_page={saved['allow_dedicated_fan_page']}",
    )
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/analyze")
async def analyze_campaign_url(campaign_url: str = Form(...)):
    url = campaign_url.strip()
    if not url.startswith(("http://", "https://")):
        return RedirectResponse(
            url=f"/campaigns?error={quote_plus('Please paste a valid http:// or https:// Content Rewards campaign URL.')}",
            status_code=303,
        )

    try:
        await log_job("campaign_analyzer", "scrape", f"Scraping campaign URL via cr_session: {url}")
        scraped = await scrape_campaign_url(url)

        doc_text = str(scraped.get("doc_text") or "")
        doc_warning = str(scraped.get("doc_warning") or "")
        if scraped.get("rules_doc_url") and doc_text:
            await log_job("campaign_analyzer", "doc_fetch", f"Loaded Google Doc rules: {scraped['rules_doc_url']}")

        audit = await asyncio.to_thread(audit_campaign_with_gemini, scraped, doc_text)
        if doc_warning:
            audit.setdefault("condition_notes", []).append(doc_warning)

        analysis_id = uuid.uuid4().hex[:12]
        PENDING_ANALYSES[analysis_id] = audit
        if len(PENDING_ANALYSES) > 20:
            oldest_key = next(iter(PENDING_ANALYSES))
            PENDING_ANALYSES.pop(oldest_key, None)

        await log_job(
            "campaign_analyzer",
            "audit_done",
            f"Dual Audit complete: Grade={audit.get('condition_grade')}, Editor={audit.get('editor_can_do')}",
        )
        return RedirectResponse(url=f"/campaigns?analysis_id={analysis_id}", status_code=303)
    except CRLoginRequiredError as exc:
        await log_job("campaign_analyzer", "login_required", str(exc), level="WARN")
        return RedirectResponse(
            url=f"/campaigns?login_required=1&error={quote_plus(str(exc))}",
            status_code=303,
        )
    except Exception as exc:
        await log_job("campaign_analyzer", "audit_error", str(exc), level="ERROR")
        return RedirectResponse(url=f"/campaigns?error={quote_plus(str(exc)[:300])}", status_code=303)


@router.post("/api/campaigns/analyze/{analysis_id}/proceed")
async def proceed_analyzed_campaign(
    analysis_id: str,
    background_tasks: BackgroundTasks,
    extra_source_urls: str = Form(""),
):
    audit = PENDING_ANALYSES.pop(analysis_id, None)
    if not audit:
        return RedirectResponse(
            url=f"/campaigns?error={quote_plus('Analysis preview expired. Please analyze the campaign URL again.')}",
            status_code=303,
        )

    afd = audit.get("auto_filled_data") or {}
    edit_rules = afd.get("edit_rules") or {}

    detected_urls = list(afd.get("source_media_urls") or [])
    manual_extras = [u.strip() for u in extra_source_urls.splitlines() if u.strip()]
    all_source_urls = list(dict.fromkeys([*detected_urls, *manual_extras]))

    total_b = float(afd.get("total_budget_usd") or 0.0)
    rem_b = float(afd.get("remaining_budget_usd") or 0.0)
    rem_pct = float(afd.get("remaining_budget_pct") or 0.0)
    if rem_pct <= 0 and total_b > 0:
        rem_pct = round((rem_b / total_b) * 100.0, 1)

    allowed_platforms = list(afd.get("allowed_platforms") or afd.get("supported_platforms") or [])
    platform_payouts = dict(afd.get("platform_payouts") or {})
    if "YouTube" in allowed_platforms and "YouTube" not in platform_payouts:
        platform_payouts["YouTube"] = {
            "rpm_usd": float(afd.get("youtube_rpm_usd") or afd.get("rpm_usd") or 0.0),
            "min_payout_usd": float(afd.get("youtube_min_payout_usd") or 0.0),
            "max_payout_usd": 0.0,
        }
    if "TikTok" in allowed_platforms and "TikTok" not in platform_payouts:
        platform_payouts["TikTok"] = {
            "rpm_usd": float(afd.get("rpm_usd") or 0.0),
            "min_payout_usd": 0.0,
            "max_payout_usd": 0.0,
        }
    saved_rpm = float(
        (afd.get("youtube_rpm_usd") if "YouTube" in allowed_platforms else 0.0)
        or (platform_payouts.get("TikTok", {}).get("rpm_usd") if "TikTok" in allowed_platforms else 0.0)
        or afd.get("rpm_usd")
        or 0.0
    )

    async with get_db() as db:
        cursor = await db.execute(
            """
            INSERT INTO campaigns (
                name, creator_name, platform_url, rules_doc_url, source_media_urls_json,
                rpm_usd, total_budget_usd, remaining_budget_usd, remaining_budget_pct,
                platforms_json, allowed_platforms, platform_payouts_json, rules_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'approved')
            """,
            (
                str(afd.get("name") or "Untitled Campaign").strip(),
                str(afd.get("creator_name") or "").strip(),
                str(afd.get("platform_url") or "").strip(),
                str(afd.get("rules_doc_url") or "").strip(),
                json.dumps(all_source_urls),
                saved_rpm,
                total_b,
                rem_b,
                rem_pct,
                json.dumps(allowed_platforms or ["YouTube"]),
                json.dumps(allowed_platforms),
                json.dumps(platform_payouts),
                json.dumps(edit_rules),
            ),
        )
        campaign_id = cursor.lastrowid
        for u in all_source_urls:
            await db.execute(
                "INSERT INTO source_videos (campaign_id, source_url, status) VALUES (?, ?, 'pending')",
                (campaign_id, u),
            )
        await db.commit()

    render_worker.wake()
    example_urls = list(afd.get("example_clip_urls") or edit_rules.get("example_clip_urls") or [])
    if example_urls:
        background_tasks.add_task(_run_sample_analysis_bg, int(campaign_id), str(example_urls[0]))

    brand_urls = list(afd.get("brand_asset_urls") or edit_rules.get("brand_asset_urls") or [])
    if brand_urls:
        background_tasks.add_task(_download_brand_assets_bg, int(campaign_id), brand_urls)

    await log_job(
        "campaign_analyzer",
        "proceed",
        f"Confirmed campaign #{campaign_id} ('{afd.get('name')}') and queued {len(all_source_urls)} source video(s)",
        ref_id=campaign_id,
    )
    return RedirectResponse(url="/campaigns", status_code=303)


async def _run_sample_analysis_bg(campaign_id: int, sample_url: str) -> None:
    try:
        await log_job("sample_analyzer", "analyze", f"Analyzing 3 frames from sample video for campaign #{campaign_id}", ref_id=campaign_id)
        async with get_db() as db:
            camp = await fetch_one_dict(db, "SELECT rules_json FROM campaigns WHERE id = ?", (campaign_id,))
        rules = safe_json_loads(camp.get("rules_json") if camp else None, {})
        blueprint = await asyncio.to_thread(analyze_sample_video, sample_url, campaign_id, rules)
        rules["sample_style"] = blueprint
        async with get_db() as db:
            await db.execute("UPDATE campaigns SET rules_json = ? WHERE id = ?", (json.dumps(rules), campaign_id))
            await db.commit()
        await log_job(
            "sample_analyzer",
            "analyze_done",
            f"Sample style learned for campaign #{campaign_id}: {blueprint.get('style_summary', 'Done')}",
            ref_id=campaign_id,
        )
    except Exception as exc:
        await log_job("sample_analyzer", "analyze_error", f"Sample analysis failed: {exc}", ref_id=campaign_id, level="WARN")


@router.post("/api/campaigns/{campaign_id}/analyze-sample")
async def trigger_sample_analysis(
    campaign_id: int,
    background_tasks: BackgroundTasks,
    sample_url: str = Form(...),
):
    url = sample_url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Valid sample video URL required")
    background_tasks.add_task(_run_sample_analysis_bg, campaign_id, url)
    return RedirectResponse(url="/campaigns", status_code=303)


async def _download_brand_assets_bg(campaign_id: int, brand_urls: list[str]) -> None:
    try:
        await log_job("brand_assets", "download", f"Downloading logos/watermarks for campaign #{campaign_id}", ref_id=campaign_id)
        assets = await asyncio.to_thread(download_brand_assets, brand_urls, campaign_id)
        n_logos = len(assets.get("logo_paths") or [])
        n_photos = len(assets.get("photo_paths") or [])
        await log_job(
            "brand_assets",
            "download_done",
            f"Brand assets ready for campaign #{campaign_id}: {n_logos} logo(s), {n_photos} photo(s)",
            ref_id=campaign_id,
        )
    except Exception as exc:
        await log_job("brand_assets", "download_error", f"Brand asset download failed: {exc}", ref_id=campaign_id, level="WARN")


@router.post("/api/campaigns/{campaign_id}/add-brand-asset")
async def add_brand_asset_url(
    campaign_id: int,
    background_tasks: BackgroundTasks,
    brand_asset_url: str = Form(...),
):
    url = brand_asset_url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Valid logo/brand asset URL required")
    async with get_db() as db:
        camp = await fetch_one_dict(db, "SELECT rules_json FROM campaigns WHERE id = ?", (campaign_id,))
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        rules = safe_json_loads(camp.get("rules_json"), {})
        urls = list(dict.fromkeys([*(rules.get("brand_asset_urls") or []), url]))
        rules["brand_asset_urls"] = urls
        rules["requires_logo_or_watermark"] = True
        await db.execute("UPDATE campaigns SET rules_json = ? WHERE id = ?", (json.dumps(rules), campaign_id))
        await db.commit()
    background_tasks.add_task(_download_brand_assets_bg, campaign_id, [url])
    return RedirectResponse(url="/campaigns", status_code=303)


@router.get("/media/brand-logo/{campaign_id}")
async def serve_campaign_brand_logo(campaign_id: int):
    assets = find_campaign_folder_assets(None, campaign_id=campaign_id)
    logo_path = assets.get("logo_path")
    if not logo_path:
        async with get_db() as db:
            rows = await fetch_all_dicts(db, "SELECT local_path FROM source_videos WHERE campaign_id = ?", (campaign_id,))
        for r in rows:
            if r.get("local_path"):
                a = find_campaign_folder_assets(r["local_path"], campaign_id=campaign_id)
                if a.get("logo_path"):
                    logo_path = a["logo_path"]
                    break
    if not logo_path or not Path(logo_path).exists():
        raise HTTPException(status_code=404, detail="Brand logo not found")
    return FileResponse(logo_path)


@router.get("/media/sample/{campaign_id}/{filename}")
async def serve_sample_screenshot(campaign_id: int, filename: str):
    safe_name = Path(filename).name
    path = settings.storage_dir / "samples" / f"camp_{campaign_id}" / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample screenshot not found")
    return FileResponse(path, media_type="image/jpeg")


@router.post("/api/campaigns/analyze/{analysis_id}/cancel")
async def cancel_analyzed_campaign(analysis_id: str):
    PENDING_ANALYSES.pop(analysis_id, None)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/create")
async def create_campaign(
    name: str = Form(...),
    creator_name: str = Form(""),
    platform_url: str = Form(""),
    rules_doc_url: str = Form(""),
    source_urls: str = Form(""),
    rpm_usd: float = Form(1.5),
    total_budget_usd: float = Form(2000.0),
    remaining_budget_usd: float = Form(1500.0),
):
    urls = [u.strip() for u in source_urls.splitlines() if u.strip()]
    remaining_pct = round((remaining_budget_usd / total_budget_usd) * 100.0, 1) if total_budget_usd > 0 else 100.0

    async with get_db() as db:
        cursor = await db.execute(
            """
            INSERT INTO campaigns (
                name, creator_name, platform_url, rules_doc_url, source_media_urls_json,
                rpm_usd, total_budget_usd, remaining_budget_usd, remaining_budget_pct,
                allowed_platforms, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '["YouTube"]', 'approved')
            """,
            (
                name.strip(),
                creator_name.strip(),
                platform_url.strip(),
                rules_doc_url.strip(),
                json.dumps(urls),
                rpm_usd,
                total_budget_usd,
                remaining_budget_usd,
                remaining_pct,
            ),
        )
        campaign_id = cursor.lastrowid
        for u in urls:
            await db.execute(
                "INSERT INTO source_videos (campaign_id, source_url, status) VALUES (?, ?, 'pending')",
                (campaign_id, u),
            )
        await db.commit()

    render_worker.wake()
    await log_job("web", "campaign_create", f"Created campaign '{name}' with {len(urls)} source video(s)", ref_id=campaign_id)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/hunt")
async def trigger_campaign_hunt(background_tasks: BackgroundTasks):
    async def _run_hunt():
        try:
            await log_job("campaign_hunter", "scan", f"Scanning {settings.content_rewards_url}")
            found = await scan_content_rewards(apply_filters=True)
            inserted = 0
            async with get_db() as db:
                for item in found:
                    await db.execute(
                        """
                        INSERT INTO campaigns (
                            external_id, name, creator_name, platform_url, rpm_usd,
                            total_budget_usd, remaining_budget_usd, remaining_budget_pct,
                            platforms_json, status, last_checked_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'discovered', datetime('now'))
                        ON CONFLICT(external_id) DO UPDATE SET
                            rpm_usd = excluded.rpm_usd,
                            remaining_budget_usd = excluded.remaining_budget_usd,
                            remaining_budget_pct = excluded.remaining_budget_pct,
                            last_checked_at = datetime('now')
                        """,
                        (
                            item["external_id"],
                            item["name"],
                            item["creator_name"],
                            item["platform_url"],
                            item["rpm_usd"],
                            item["total_budget_usd"],
                            item["remaining_budget_usd"],
                            item["remaining_budget_pct"],
                            json.dumps(item["platforms"]),
                        ),
                    )
                    inserted += 1
                await db.commit()
            await log_job("campaign_hunter", "scan_done", f"Hunter scan finished: {inserted} eligible campaign(s)")
        except Exception as exc:
            await log_job("campaign_hunter", "scan_error", str(exc), level="ERROR")

    background_tasks.add_task(_run_hunt)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/hunter-login")
async def launch_hunter_login(background_tasks: BackgroundTasks):
    background_tasks.add_task(open_hunter_login_session)
    await log_job("campaign_hunter", "login_browser", "Opened interactive Content Rewards browser session")
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/{campaign_id}/parse-rules")
async def parse_campaign_rules_endpoint(campaign_id: int):
    async with get_db() as db:
        camp = await fetch_one_dict(db, "SELECT * FROM campaigns WHERE id = ?", (campaign_id,))
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        doc_url = camp.get("rules_doc_url", "").strip()
        if not doc_url:
            raise HTTPException(status_code=400, detail="Campaign has no rules_doc_url")

    rules = await parse_campaign_doc(doc_url)
    extracted_urls = rules.get("source_media_urls") or []

    async with get_db() as db:
        existing_urls = safe_json_loads(camp.get("source_media_urls_json"), [])
        merged = list(dict.fromkeys([*existing_urls, *extracted_urls]))
        await db.execute(
            "UPDATE campaigns SET rules_json = ?, source_media_urls_json = ?, last_checked_at = datetime('now') WHERE id = ?",
            (json.dumps(rules), json.dumps(merged), campaign_id),
        )
        await db.commit()

    await log_job("doc_parser", "parse_rules", f"Parsed Google Doc rules for campaign #{campaign_id}", ref_id=campaign_id)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/{campaign_id}/add-source")
async def add_source_video(campaign_id: int, source_url: str = Form(...)):
    url = source_url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="Source URL required")
    mid = extract_media_id(url) or ""
    async with get_db() as db:
        await db.execute(
            "INSERT INTO source_videos (campaign_id, source_url, media_id, status) VALUES (?, ?, ?, 'pending')",
            (campaign_id, url, mid),
        )
        await db.commit()
    render_worker.wake()
    await log_job("web", "add_source", f"Queued source video for campaign #{campaign_id}", ref_id=campaign_id)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/{campaign_id}/status")
async def update_campaign_status(campaign_id: int, status: str = Form(...)):
    async with get_db() as db:
        await db.execute("UPDATE campaigns SET status = ? WHERE id = ?", (status, campaign_id))
        await db.commit()
    if status == "paused":
        render_worker.pause_campaign(campaign_id)
    else:
        render_worker.resume_campaign(campaign_id)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/campaigns/{campaign_id}/delete")
async def delete_campaign(campaign_id: int):
    render_worker.abort_campaign(campaign_id)
    async with get_db() as db:
        camp = await fetch_one_dict(db, "SELECT name FROM campaigns WHERE id = ?", (campaign_id,))
        await db.execute("DELETE FROM campaigns WHERE id = ?", (campaign_id,))
        await db.commit()
    name = camp["name"] if camp else f"#{campaign_id}"
    await log_job("web", "campaign_delete", f"Deleted campaign '{name}' (#{campaign_id})", ref_id=campaign_id)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/sources/{source_id}/retry")
async def retry_source_video(source_id: int):
    async with get_db() as db:
        src = await fetch_one_dict(db, "SELECT id, campaign_id, local_path FROM source_videos WHERE id = ?", (source_id,))
        if not src:
            raise HTTPException(status_code=404, detail="Source video not found")
        # Keep local_path and transcript_path intact so cached downloads & transcripts are reused!
        await db.execute(
            "UPDATE source_videos SET status = 'pending', error_message = '' WHERE id = ?",
            (source_id,),
        )
        await db.commit()
    render_worker.wake()
    await log_job(
        "web",
        "source_retry",
        f"Retrying source #{source_id} (reusing cached video/transcript if present)",
        ref_id=source_id,
    )
    return RedirectResponse(url="/campaigns", status_code=303)


@router.post("/api/sources/{source_id}/delete")
async def delete_source_video(source_id: int):
    render_worker.abort_source(source_id)
    async with get_db() as db:
        await db.execute("DELETE FROM source_videos WHERE id = ?", (source_id,))
        await db.commit()
    await log_job("web", "source_delete", f"Deleted source video #{source_id}", ref_id=source_id)
    return RedirectResponse(url="/campaigns", status_code=303)


@router.get("/media/source/{source_id}")
async def stream_source_video(source_id: int):
    async with get_db() as db:
        src = await fetch_one_dict(db, "SELECT local_path FROM source_videos WHERE id = ?", (source_id,))
    if not src or not src.get("local_path"):
        raise HTTPException(status_code=404, detail="Source video not downloaded yet")
    path = Path(src["local_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Raw video file missing on disk")
    return FileResponse(path, media_type="video/mp4")


# ---------------------------------------------------------------------------
# MANUAL CLIPPER TAB (No-Rules Freestyle YouTube Clipper)
# ---------------------------------------------------------------------------
def _parse_mmss_optional(raw: str | None) -> float | None:
    txt = (raw or "").strip()
    if not txt:
        return None
    parts = txt.split(":")
    try:
        if len(parts) == 1:
            val = float(parts[0])
        elif len(parts) == 2:
            val = float(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            val = float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        else:
            return None
        return max(0.0, val)
    except ValueError:
        return None


async def _get_or_create_manual_campaign_id(db) -> int:
    row = await fetch_one_dict(
        db,
        "SELECT id FROM campaigns WHERE external_id = 'manual_freestyle' LIMIT 1",
    )
    if row:
        return int(row["id"])
    manual_rules = {
        "is_manual_mode": True,
        "require_bg_music": True,
        "allow_silence_cuts": True,
        "allow_zoom_sfx": True,
        "allow_broll_overlays": True,
        "allow_camera_switching": True,
        "allow_background_music": True,
        "campaign_summary": "Manual Freestyle YouTube Clipper — no campaign rules, essential video-matched BG sound and tight retention cutting.",
    }
    cur = await db.execute(
        """
        INSERT INTO campaigns (
            external_id, name, creator_name, platform_url, rules_doc_url,
            source_media_urls_json, rpm_usd, total_budget_usd, remaining_budget_usd,
            remaining_budget_pct, platforms_json, allowed_platforms, platform_payouts_json,
            rules_json, status, last_checked_at
        ) VALUES (
            'manual_freestyle', 'Manual Clipper', 'Freestyle', 'manual://freestyle', '',
            '[]', 0.0, 0.0, 0.0, 100.0,
            '["youtube_shorts", "tiktok"]', '["YouTube", "TikTok"]', '{}',
            ?, 'active', datetime('now')
        )
        """,
        (json.dumps(manual_rules),),
    )
    await db.commit()
    return int(cur.lastrowid)


@router.get("/manual", response_class=HTMLResponse)
async def manual_clipper_page(request: Request, queued: int = 0, error: str | None = None):
    async with get_db() as db:
        manual_camp_id = await _get_or_create_manual_campaign_id(db)
        sources = await fetch_all_dicts(
            db,
            """
            SELECT sv.*,
                   (SELECT COUNT(*) FROM clips cl WHERE cl.source_video_id = sv.id AND cl.status != 'rejected') AS total_clips,
                   (SELECT COUNT(*) FROM clips cl WHERE cl.source_video_id = sv.id AND cl.status IN ('ready_for_review', 'saved', 'approved', 'uploaded', 'submitted')) AS rendered_clips
            FROM source_videos sv
            WHERE sv.campaign_id = ?
            ORDER BY sv.id DESC
            LIMIT 30
            """,
            (manual_camp_id,),
        )
        for sv in sources:
            sv["opts"] = safe_json_loads(sv.get("manual_options_json"), {})
            lp = sv.get("local_path") or ""
            try:
                sv["file_size_mb"] = round(Path(lp).stat().st_size / 1048576.0, 1) if lp and Path(lp).exists() else None
            except Exception:
                sv["file_size_mb"] = None

        recent_clips = await fetch_all_dicts(
            db,
            """
            SELECT cl.*, ch.name AS channel_name, ch.slot_code AS channel_slot
            FROM clips cl
            LEFT JOIN channels ch ON ch.id = cl.channel_id
            WHERE cl.campaign_id = ?
              AND cl.rendered_path != ''
              AND cl.status != 'rejected'
            ORDER BY cl.id DESC
            LIMIT 12
            """,
            (manual_camp_id,),
        )
        for cl in recent_clips:
            cl["plan"] = safe_json_loads(cl.get("plan_json"), {})
            cl["has_cover"] = (settings.rendered_clips_dir / f"clip_{cl['id']}_cover.jpg").exists()
            rp = cl.get("rendered_path") or ""
            try:
                cl["file_size_mb"] = round(Path(rp).stat().st_size / 1048576.0, 1) if rp and Path(rp).exists() else None
            except Exception:
                cl["file_size_mb"] = None

        channels = await fetch_all_dicts(db, "SELECT * FROM channels WHERE is_active = 1 ORDER BY id ASC")

    music_tracks = sorted(
        p.stem for p in settings.music_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".m4a", ".ogg")
    ) if settings.music_dir.exists() else []

    ctx = _base_context(request, "manual")
    ctx["sources"] = sources
    ctx["recent_clips"] = recent_clips
    ctx["channels"] = channels
    ctx["preset_choices"] = list_preset_choices()
    ctx["mood_choices"] = list_mood_choices()
    ctx["mode_choices"] = list_mode_choices()
    ctx["preset_map"] = CONTENT_PRESETS
    ctx["mood_map"] = MOOD_PROFILES
    ctx["mode_map"] = MODE_PROFILES
    ctx["music_tracks"] = music_tracks
    ctx["pexels_configured"] = bool((settings.pexels_api_key or "").strip())
    ctx["default_jump_cuts"] = bool(settings.enable_jump_cuts)
    ctx["default_depth_layer"] = bool(settings.enable_depth_layer)
    ctx["queued"] = int(queued)
    ctx["error"] = error
    return templates.TemplateResponse(request, "manual.html", ctx)


@router.post("/api/manual/preflight")
async def preflight_manual_urls(request: Request):
    """Fast metadata-only size check before starting a Quick Clip download."""
    from modules.downloader import probe_url_download_size
    import shutil as _shutil

    body = await request.json()
    raw_text = str(body.get("urls_text") or "")
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()][:8]
    if not lines:
        return JSONResponse({"items": [], "total_download_mb": 0.0, "free_disk_gb": 0.0})

    results = await asyncio.gather(*(asyncio.to_thread(probe_url_download_size, ln) for ln in lines))
    total_dl_mb = round(sum(float(r["download_mb"]) for r in results if r.get("download_mb") is not None), 1)
    try:
        free_gb = round(_shutil.disk_usage(settings.storage_dir).free / (1024 ** 3), 2)
    except Exception:
        free_gb = 0.0
    return JSONResponse({
        "items": list(results),
        "total_download_mb": total_dl_mb,
        "free_disk_gb": free_gb,
    })


@router.post("/api/manual/clip")
async def create_manual_clip_job(
    source_urls: str = Form(""),
    source_url: str = Form(""),
    preset: str = Form("auto"),
    mood: str = Form("auto"),
    mode: str = Form("auto"),
    max_clips: int = Form(5),
    clip_length: str = Form("25-55"),
    enable_jump_cuts: str = Form("0"),
    enable_depth_layer: str = Form("0"),
    speed_factor: str = Form("1.0"),
    framing_mode: str = Form("vertical_9_16"),
    focus_prompt: str = Form(""),
    start_time: str = Form(""),
    end_time: str = Form(""),
):
    raw_lines = [ln.strip().strip('"').strip("'") for ln in (source_urls or source_url or "").splitlines() if ln.strip()]
    valid_inputs: list[str] = []
    for item in raw_lines:
        if item.lower().startswith(("http://", "https://")):
            valid_inputs.append(item)
        else:
            lp = Path(item)
            if lp.is_file():
                valid_inputs.append(str(lp.resolve()))
    if not valid_inputs:
        err_msg = "Paste at least one valid YouTube URL (https://...) or an existing local video file path (e.g. C:/Videos/ep1.mp4)."
        return RedirectResponse(
            url=f"/manual?error={quote_plus(err_msg)}",
            status_code=303,
        )

    len_map = {
        "15-40": (15, 40),
        "25-55": (25, 55),
        "35-58": (35, 58),
    }
    min_sec, max_sec = len_map.get(clip_length, (25, 55))
    ms = _parse_mmss_optional(start_time)
    me = _parse_mmss_optional(end_time)
    if ms is not None and me is not None and me <= ms:
        return RedirectResponse(
            url=f"/manual?error={quote_plus('End time must be greater than Start time (e.g. 05:10 to 12:30).')}",
            status_code=303,
        )

    req_p = preset.strip().lower() if preset.strip().lower() in CONTENT_PRESETS else "auto"
    req_m = mood.strip().lower() if mood.strip().lower() in MOOD_PROFILES else "auto"
    req_md = mode.strip().lower() if mode.strip().lower() in MODE_PROFILES else "auto"
    jump_cuts_on = enable_jump_cuts.strip().lower() in ("1", "true", "on", "yes")
    depth_layer_on = enable_depth_layer.strip().lower() in ("1", "true", "on", "yes") and req_md != "raw"
    try:
        spd = max(1.0, min(1.05, float(speed_factor or "1.0")))
    except ValueError:
        spd = 1.0

    opts = {
        "is_manual_mode": True,
        "requested_preset": req_p,
        "requested_mood": req_m,
        "requested_mode": req_md,
        "min_viral_score_10": 7.0,
        "max_clips": max(1, min(12, int(max_clips))),
        "min_clip_seconds": min_sec,
        "max_clip_seconds": max_sec,
        "require_bg_music": req_m != "raw",
        "allow_silence_cuts": jump_cuts_on,
        "enable_depth_layer": depth_layer_on,
        "speed_factor": spd,
        "framing_mode": framing_mode.strip().lower() or "vertical_9_16",
        "focus_prompt": focus_prompt.strip()[:300],
        "manual_start_sec": ms,
        "manual_end_sec": me,
    }

    async with get_db() as db:
        manual_camp_id = await _get_or_create_manual_campaign_id(db)
        queued_ids: list[int] = []
        for entry in valid_inputs[:15]:
            mid = extract_media_id(entry) or ""
            cur = await db.execute(
                """
                INSERT INTO source_videos (
                    campaign_id, source_url, media_id, status, manual_options_json,
                    requested_preset, requested_mood, requested_mode
                ) VALUES (?, ?, ?, 'pending', ?, ?, ?, ?)
                """,
                (manual_camp_id, entry, mid, json.dumps(opts), req_p, req_m, req_md),
            )
            queued_ids.append(int(cur.lastrowid))
        await db.commit()

    render_worker.wake()
    await log_job(
        "web",
        "manual_clip_queued",
        f"Quick Clip queued {len(queued_ids)} video(s) [Requested: Preset={req_p} | Mood={req_m} | Mode={req_md}]",
        ref_id=queued_ids[0] if queued_ids else None,
    )
    return RedirectResponse(url=f"/manual?queued={len(queued_ids)}", status_code=303)


@router.post("/api/manual/sources/{source_id}/retry")
async def retry_manual_source(source_id: int):
    render_worker.paused = False
    async with get_db() as db:
        await db.execute(
            "UPDATE source_videos SET status = 'pending', error_message = '' WHERE id = ?",
            (source_id,),
        )
        await db.commit()
    render_worker.wake()
    await log_job("web", "manual_source_retry", f"Retrying Manual Clipper source #{source_id}", ref_id=source_id)
    return RedirectResponse(url="/manual", status_code=303)


@router.post("/api/manual/sources/{source_id}/stop")
async def stop_manual_source(source_id: int):
    render_worker.abort_source(source_id)
    async with get_db() as db:
        await db.execute(
            "UPDATE source_videos SET status = 'stopped', error_message = 'Stopped by user' WHERE id = ?",
            (source_id,),
        )
        await db.execute(
            "DELETE FROM clips WHERE source_video_id = ? AND status IN ('planned', 'rendering')",
            (source_id,),
        )
        await db.commit()
    await log_job("web", "manual_source_stop", f"Stopped Manual Clipper source #{source_id}", ref_id=source_id)
    return RedirectResponse(url="/manual", status_code=303)


@router.post("/api/manual/worker/{action}")
async def control_manual_worker(action: str):
    if action == "pause":
        render_worker.paused = True
        await log_job("web", "worker_pause", "Paused Render Worker from Quick Clip")
    elif action == "resume":
        render_worker.paused = False
        render_worker.wake()
        await log_job("web", "worker_resume", "Resumed Render Worker from Quick Clip")
    else:
        raise HTTPException(status_code=400, detail="Unknown action")
    return RedirectResponse(url="/manual", status_code=303)


@router.post("/api/manual/sources/{source_id}/delete")
async def delete_manual_source(source_id: int):
    render_worker.abort_source(source_id)
    async with get_db() as db:
        await db.execute("DELETE FROM source_videos WHERE id = ?", (source_id,))
        await db.commit()
    await log_job("web", "manual_source_delete", f"Deleted Manual Clipper source #{source_id}", ref_id=source_id)
    return RedirectResponse(url="/manual", status_code=303)


# ---------------------------------------------------------------------------
# REVIEW TAB (Fast Human Approval Station)
# ---------------------------------------------------------------------------
@router.get("/review", response_class=HTMLResponse)
async def review_page(request: Request, view: str = "ready", approved_id: int | None = None):
    current_view = view if view in ("ready", "saved", "uploaded") else "ready"
    active_tab = "saved" if current_view == "saved" else "review"
    return await _render_review_or_saved(request, current_view=current_view, active_tab=active_tab, approved_id=approved_id)


@router.get("/saved", response_class=HTMLResponse)
async def saved_videos_page(request: Request):
    return await _render_review_or_saved(request, current_view="saved", active_tab="saved")


async def _render_review_or_saved(
    request: Request,
    current_view: str,
    active_tab: str,
    approved_id: int | None = None,
) -> HTMLResponse:
    async with get_db() as db:
        if current_view == "uploaded":
            clips = await fetch_all_dicts(
                db,
                """
                SELECT cl.*, c.name AS campaign_name, c.rpm_usd, c.allowed_platforms AS campaign_platforms,
                       c.platform_url AS campaign_url, c.rules_json AS campaign_rules_json
                FROM clips cl
                JOIN campaigns c ON c.id = cl.campaign_id
                WHERE cl.status IN ('approved', 'uploading', 'uploaded', 'submitted', 'failed')
                  AND cl.rendered_path != ''
                ORDER BY cl.updated_at DESC, cl.id DESC
                """,
            )
        else:
            target_status = "saved" if current_view == "saved" else "ready_for_review"
            clips = await fetch_all_dicts(
                db,
                """
                SELECT cl.*, c.name AS campaign_name, c.rpm_usd, c.allowed_platforms AS campaign_platforms,
                       c.platform_url AS campaign_url, c.rules_json AS campaign_rules_json
                FROM clips cl
                JOIN campaigns c ON c.id = cl.campaign_id
                WHERE cl.status = ?
                ORDER BY cl.updated_at DESC, cl.id DESC
                """,
                (target_status,),
            )
        logo_cache: dict[int, bool] = {}
        for cl in clips:
            cl["plan"] = safe_json_loads(cl.get("plan_json"), {})
            cl["resolved_preset_eff"] = str(cl.get("resolved_preset") or cl["plan"].get("resolved_preset") or "").strip().lower()
            cl["resolved_mood_eff"] = str(cl.get("resolved_mood") or cl["plan"].get("resolved_mood") or "").strip().lower()
            cl["resolved_mode_eff"] = str(cl.get("resolved_mode") or cl["plan"].get("resolved_mode") or "").strip().lower()
            p_info = resolve_preset_profile(cl["resolved_preset_eff"])
            cl["preset_accent"] = p_info["accent_color"] if p_info else "#FFE600"
            cl["allowed_platforms"] = safe_json_loads(cl.get("campaign_platforms"), [])
            camp_rules = safe_json_loads(cl.get("campaign_rules_json"), {})
            cid = int(cl["campaign_id"])
            if cid not in logo_cache:
                logo_cache[cid] = bool(find_campaign_folder_assets(None, campaign_id=cid).get("logo_path"))
            cl["is_manual_clip"] = str(cl.get("campaign_url") or "").startswith("manual://")
            cl["compliance"] = (
                {"total": 0, "passed": 0, "all_ok": True, "items": []}
                if cl["is_manual_clip"]
                else compute_clip_compliance(cl, camp_rules, has_brand_logo=logo_cache[cid])
            )
            cover_file = settings.rendered_clips_dir / f"clip_{cl['id']}_cover.jpg"
            cl["has_cover"] = cover_file.exists()
            clean_p_raw = str(cl.get("clean_path") or cl["plan"].get("clean_path") or "")
            clean_cand = Path(clean_p_raw) if clean_p_raw else (settings.rendered_clips_dir / f"clip_{cl['id']}_clean.mp4")
            cl["has_clean_cache"] = bool(clean_cand.exists() and clean_cand.stat().st_size > 10_000)
            cl["hook_banner_eff"] = str(cl["plan"].get("hook_banner_text") or cl.get("hook_text") or "").strip()
            cl["depth_beats_applied"] = int(cl["plan"].get("depth_beats_applied") or 0)
            cl["depth_enabled_eff"] = bool(cl["plan"].get("enable_depth_layer", cl["resolved_mode_eff"] != "raw"))
            _applied_txts = cl["plan"].get("depth_beats_applied_texts") or []
            _plan_dbs = cl["plan"].get("depth_beats") or []
            cl["depth_text_eff"] = str(
                cl["plan"].get("depth_text_override")
                or (_applied_txts[0] if _applied_txts else "")
                or (_plan_dbs[0].get("text") if (_plan_dbs and isinstance(_plan_dbs[0], dict)) else "")
                or ""
            ).strip()
            r_words = cl["plan"].get("rendered_words") if isinstance(cl["plan"].get("rendered_words"), list) else []
            cl["subtitle_editor_text"] = format_words_for_editor(r_words) if r_words else ""
            cl["trim_start_offset"] = float(cl["plan"].get("trim_start_offset") or 0.0)
            cl["trim_end_cut"] = float(cl["plan"].get("trim_end_cut") or 0.0)
            post_url = str(cl.get("youtube_url") or "")
            cl["is_real_post_url"] = bool(post_url) and ("tiktokstudio/content" not in post_url.lower())
            rp = cl.get("rendered_path") or ""
            try:
                cl["file_size_mb"] = round(Path(rp).stat().st_size / 1048576.0, 1) if rp and Path(rp).exists() else None
            except Exception:
                cl["file_size_mb"] = None
        ready_row = await fetch_one_dict(db, "SELECT COUNT(*) AS cnt FROM clips WHERE status = 'ready_for_review'")
        saved_row = await fetch_one_dict(db, "SELECT COUNT(*) AS cnt FROM clips WHERE status = 'saved'")
        uploaded_row = await fetch_one_dict(
            db,
            "SELECT COUNT(*) AS cnt FROM clips WHERE status IN ('approved', 'uploading', 'uploaded', 'submitted', 'failed') AND rendered_path != ''",
        )
        channels = await fetch_all_dicts(db, "SELECT * FROM channels WHERE is_active = 1 ORDER BY id ASC")
        for ch in channels:
            ch["uploads_today"] = await get_channel_uploads_today(db, int(ch["id"]))

    ctx = _base_context(request, active_tab)
    ctx["clips"] = clips
    ctx["channels"] = channels
    ctx["preset_choices"] = list_preset_choices()
    ctx["mood_choices"] = list_mood_choices()
    ctx["mode_choices"] = list_mode_choices()
    ctx["preset_map"] = CONTENT_PRESETS
    ctx["mood_map"] = MOOD_PROFILES
    ctx["mode_map"] = MODE_PROFILES
    ctx["current_view"] = current_view
    ctx["approved_id"] = approved_id
    ctx["ready_count"] = int(ready_row["cnt"]) if ready_row else 0
    ctx["saved_count"] = int(saved_row["cnt"]) if saved_row else 0
    ctx["uploaded_count"] = int(uploaded_row["cnt"]) if uploaded_row else 0
    return templates.TemplateResponse(request, "review.html", ctx)


@router.get("/media/clip/{clip_id}/cover")
async def serve_clip_cover(clip_id: int):
    cover_path = settings.rendered_clips_dir / f"clip_{clip_id}_cover.jpg"
    if not cover_path.exists():
        raise HTTPException(status_code=404, detail="Cover image not found")
    return FileResponse(cover_path, media_type="image/jpeg")


@router.get("/media/clip/{clip_id}")
async def stream_clip_video(clip_id: int, download: int = 0):
    async with get_db() as db:
        clip = await fetch_one_dict(db, "SELECT rendered_path, title FROM clips WHERE id = ?", (clip_id,))
    if not clip or not clip.get("rendered_path"):
        raise HTTPException(status_code=404, detail="Clip video not found")
    path = Path(clip["rendered_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Rendered file missing on disk")
    if download:
        import re as _re
        slug = _re.sub(r"[^a-zA-Z0-9_-]+", "_", str(clip.get("title") or f"clip_{clip_id}")).strip("_")[:50]
        return FileResponse(path, media_type="video/mp4", filename=f"clip_{clip_id}_{slug}.mp4")
    return FileResponse(path, media_type="video/mp4")


@router.post("/api/clips/{clip_id}/rerender")
async def rerender_clip_with_style(
    clip_id: int,
    preset: str = Form("podcast"),
    mood: str = Form("dark"),
    mode: str = Form("viral"),
    enable_depth_layer: str = Form("0"),
    depth_text_override: str = Form(""),
    return_view: str = Form("ready"),
):
    p_key = preset.strip().lower()
    m_key = mood.strip().lower()
    md_key = mode.strip().lower()
    p_prof = resolve_preset_profile(p_key) or CONTENT_PRESETS["podcast"]
    m_prof = resolve_mood_profile(m_key) or MOOD_PROFILES["dark"]
    md_prof = resolve_mode_profile(md_key) or MODE_PROFILES["viral"]
    depth_on = enable_depth_layer.strip().lower() in ("1", "true", "on", "yes")
    depth_txt_ov = depth_text_override.strip()[:48]

    async with get_db() as db:
        clip = await fetch_one_dict(db, "SELECT * FROM clips WHERE id = ?", (clip_id,))
        if not clip:
            raise HTTPException(status_code=404, detail="Clip not found")
        plan = safe_json_loads(clip.get("plan_json"), {})
        plan["is_manual_mode"] = True
        plan["requested_preset"] = p_prof["key"]
        plan["requested_mood"] = m_prof["key"]
        plan["requested_mode"] = md_prof["key"]
        plan["resolved_preset"] = p_prof["key"]
        plan["resolved_mood"] = m_prof["key"]
        plan["resolved_mode"] = md_prof["key"]
        plan["accent_color"] = p_prof["accent_color"]
        plan["music_mood"] = m_prof["fallback_music_mood"] if m_prof["allow_music"] else "none"
        plan["allow_silence_cuts"] = bool(md_prof["enable_jump_cuts"])
        plan["enable_depth_layer"] = depth_on
        plan["depth_text_override"] = depth_txt_ov
        if not depth_on:
            plan["depth_beats_applied"] = 0
            plan["depth_beats_applied_texts"] = []
        st = dict(plan.get("sample_style") or {})
        st["caption_style"] = md_prof["caption_preset"]
        st["caption_color_hex"] = p_prof["accent_color"]
        plan["sample_style"] = st

        await db.execute(
            """
            UPDATE clips
            SET plan_json = ?,
                requested_preset = ?, requested_mood = ?, requested_mode = ?,
                resolved_preset = ?, resolved_mood = ?, resolved_mode = ?,
                status = 'planned', error_message = '', updated_at = datetime('now')
            WHERE id = ?
            """,
            (
                json.dumps(plan),
                p_prof["key"],
                m_prof["key"],
                md_prof["key"],
                p_prof["key"],
                m_prof["key"],
                md_prof["key"],
                clip_id,
            ),
        )
        await db.commit()

    render_worker.wake()
    await log_job(
        "web",
        "clip_rerender",
        f"Queued Clip #{clip_id} re-render -> Preset: {p_prof['key']} | Mood: {m_prof['key']} | Mode: {md_prof['key']}",
        ref_id=clip_id,
    )
    dest = f"/review?view={return_view}" if return_view in ("saved", "uploaded") else "/review"
    return RedirectResponse(url=dest, status_code=303)


@router.post("/api/clips/{clip_id}/regenerate-metadata")
async def api_regenerate_clip_metadata(clip_id: int):
    """Fast text-only Gemini call to refresh Title & Description (+ niche hashtags) without re-rendering video."""
    async with get_db() as db:
        clip = await fetch_one_dict(
            db,
            """
            SELECT cl.*, sv.title AS source_title, sv.transcript_path,
                   c.name AS campaign_name, c.platform_url AS campaign_url, c.rules_json AS campaign_rules_json
            FROM clips cl
            JOIN source_videos sv ON sv.id = cl.source_video_id
            JOIN campaigns c ON c.id = cl.campaign_id
            WHERE cl.id = ?
            """,
            (clip_id,),
        )
        if not clip:
            raise HTTPException(status_code=404, detail="Clip not found")

    plan = safe_json_loads(clip.get("plan_json"), {})
    camp_rules = safe_json_loads(clip.get("campaign_rules_json"), {})
    is_manual_clip = str(clip.get("campaign_url") or "").startswith("manual://")
    preset_key = str(clip.get("resolved_preset") or plan.get("resolved_preset") or "podcast").strip().lower()
    plat = str(clip.get("target_platform") or "youtube").strip().lower() or "youtube"

    # Extract spoken transcript for this exact clip window
    clip_transcript = ""
    r_words = plan.get("rendered_words")
    if isinstance(r_words, list) and r_words:
        clip_transcript = " ".join(str(w.get("word") or "").strip() for w in r_words if str(w.get("word") or "").strip())
    if not clip_transcript and clip.get("transcript_path"):
        tr_p = Path(str(clip["transcript_path"]))
        if tr_p.exists():
            try:
                tr_data = safe_json_loads(tr_p.read_text(encoding="utf-8"), {})
                s0, e0 = float(clip["start_sec"]), float(clip["end_sec"])
                w_list = tr_data.get("words") or []
                if w_list:
                    clip_transcript = " ".join(
                        str(w.get("word") or "").strip()
                        for w in w_list
                        if float(w.get("end", 0)) > s0 and float(w.get("start", 0)) < e0
                    )
                else:
                    segs = tr_data.get("segments") or []
                    clip_transcript = " ".join(
                        str(s.get("text") or "").strip()
                        for s in segs
                        if float(s.get("end", 0)) > s0 and float(s.get("start", 0)) < e0
                    )
            except Exception:
                pass
    if not clip_transcript:
        clip_transcript = f"{clip.get('hook_text') or ''} {clip.get('title') or ''} {clip.get('description') or ''}".strip()

    try:
        meta = await asyncio.to_thread(
            regenerate_clip_metadata,
            clip_transcript=clip_transcript,
            video_title=str(clip.get("source_title") or ""),
            campaign_name=str(clip.get("campaign_name") or ""),
            preset_key=preset_key,
            current_title=str(clip.get("title") or ""),
            campaign_rules=camp_rules,
            platform=plat,
            is_manual_clip=is_manual_clip,
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)[:260]}, status_code=500)

    new_title = meta["title"]
    new_desc = meta["description"]
    async with get_db() as db:
        await db.execute(
            "UPDATE clips SET title = ?, description = ?, updated_at = datetime('now') WHERE id = ?",
            (new_title, new_desc, clip_id),
        )
        await db.commit()

    await log_job("web", "regenerate_metadata", f"Regenerated title & description for Clip #{clip_id}", ref_id=clip_id)
    return JSONResponse({"ok": True, "title": new_title, "description": new_desc})


@router.post("/api/clips/{clip_id}/fast-reburn")
async def api_fast_reburn_clip(
    clip_id: int,
    hook_banner_text: str = Form(""),
    subtitle_text: str = Form(""),
    trim_start_delta: float = Form(0.0),
    trim_end_delta: float = Form(0.0),
):
    """
    Review Queue Power Control:
      - Edit any caption word or `hook_banner_text` and re-burn `.ass` + banner onto cached
        `clip_{id}_clean.mp4` in ~2s on GPU (no Whisper or face tracking).
      - Apply `-0.5s / +0.5s` start/end trim nudges (instant on clean cache when trimming inward;
        automatically queues a fast GPU render from source if expanding outward).
    """
    import time as _time

    async with get_db() as db:
        clip = await fetch_one_dict(
            db,
            """
            SELECT cl.*, sv.local_path, sv.transcript_path
            FROM clips cl
            JOIN source_videos sv ON sv.id = cl.source_video_id
            WHERE cl.id = ?
            """,
            (clip_id,),
        )
        if not clip:
            raise HTTPException(status_code=404, detail="Clip not found")

    plan = safe_json_loads(clip.get("plan_json"), {})
    existing_words = list(plan.get("rendered_words") or [])
    if not existing_words and clip.get("transcript_path") and Path(clip["transcript_path"]).exists():
        try:
            tr_w = safe_json_loads(Path(clip["transcript_path"]).read_text(encoding="utf-8"), {}).get("words") or []
            s0, e0 = float(clip["start_sec"]), float(clip["end_sec"])
            existing_words = [
                {
                    "word": str(w.get("word") or "").strip(),
                    "start": round(max(0.0, float(w["start"]) - s0), 3),
                    "end": round(max(0.05, float(w["end"]) - s0), 3),
                }
                for w in tr_w
                if float(w.get("end", 0)) > s0 and float(w.get("start", 0)) < e0 and str(w.get("word") or "").strip()
            ]
        except Exception:
            existing_words = []

    if subtitle_text.strip():
        parsed_words = parse_edited_subtitle_lines(subtitle_text, fallback_words=existing_words)
        if parsed_words:
            existing_words = parsed_words

    cur_trim_s = float(plan.get("trim_start_offset") or 0.0)
    cur_trim_e = float(plan.get("trim_end_cut") or 0.0)
    # trim_start_delta > 0 trims start inward (+0.5s); < 0 expands start earlier (-0.5s)
    # trim_end_delta < 0 trims end inward (-0.5s); > 0 expands end later (+0.5s)
    new_trim_s = round(cur_trim_s + float(trim_start_delta), 2)
    new_trim_e = round(cur_trim_e - float(trim_end_delta), 2)

    clean_p_raw = str(clip.get("clean_path") or plan.get("clean_path") or "")
    clean_path = Path(clean_p_raw) if clean_p_raw else (settings.rendered_clips_dir / f"clip_{clip_id}_clean.mp4")
    can_instant = clean_path.exists() and clean_path.stat().st_size > 10_000 and new_trim_s >= 0.0 and new_trim_e >= 0.0

    new_hook = hook_banner_text.strip()
    plan["hook_banner_text"] = new_hook
    plan["rendered_words"] = existing_words

    if can_instant:
        plan["trim_start_offset"] = new_trim_s
        plan["trim_end_cut"] = new_trim_e
        try:
            out_path, ass_path, new_dur = await asyncio.to_thread(
                fast_reburn_clip,
                clip_id=clip_id,
                clean_video_path=clean_path,
                rendered_words=existing_words,
                plan=plan,
                hook_banner_text=new_hook,
                trim_start_offset=new_trim_s,
                trim_end_cut=new_trim_e,
            )
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)[:300]}, status_code=500)

        new_size_mb = round(out_path.stat().st_size / 1048576.0, 1) if out_path.exists() else 0.0
        new_start_abs = round(max(0.0, float(clip["start_sec"]) + float(trim_start_delta)), 2)
        new_end_abs = round(max(new_start_abs + 3.0, float(clip["end_sec"]) + float(trim_end_delta)), 2)
        async with get_db() as db:
            await db.execute(
                """
                UPDATE clips
                SET hook_text = ?, start_sec = ?, end_sec = ?, duration_sec = ?,
                    subtitle_path = ?, rendered_path = ?, plan_json = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (new_hook, new_start_abs, new_end_abs, round(new_dur, 2), str(ass_path), str(out_path), json.dumps(plan), clip_id),
            )
            await db.commit()

        await log_job("web", "fast_reburn", f"Fast re-burned Clip #{clip_id} in place ({new_dur:.1f}s, {new_size_mb:.1f} MB)", ref_id=clip_id)
        return JSONResponse({
            "ok": True,
            "mode": "instant",
            "duration_sec": round(new_dur, 2),
            "start_sec": new_start_abs,
            "end_sec": new_end_abs,
            "file_size_mb": new_size_mb,
            "video_url": f"/media/clip/{clip_id}?v={int(_time.time() * 1000)}",
            "message": f"Re-burned in seconds ({new_dur:.1f}s, {new_size_mb:.1f} MB)",
        })

    # Fallback: outward trim expansion (or missing clean cache) -> adjust start/end and queue full GPU render
    if not clip.get("local_path") or not Path(clip["local_path"]).exists():
        return JSONResponse(
            {
                "ok": False,
                "error": "Cannot expand trim outward because the raw source video was already cleaned from disk (inward trims & subtitle edits still work when clean cache exists).",
            },
            status_code=400,
        )

    new_start_abs = round(max(0.0, float(clip["start_sec"]) + float(trim_start_delta)), 2)
    new_end_abs = round(max(new_start_abs + 5.0, float(clip["end_sec"]) + float(trim_end_delta)), 2)
    new_dur_abs = round(new_end_abs - new_start_abs, 2)
    plan["trim_start_offset"] = 0.0
    plan["trim_end_cut"] = 0.0
    async with get_db() as db:
        await db.execute(
            """
            UPDATE clips
            SET hook_text = ?, start_sec = ?, end_sec = ?, duration_sec = ?,
                plan_json = ?, status = 'planned', error_message = '', updated_at = datetime('now')
            WHERE id = ?
            """,
            (new_hook, new_start_abs, new_end_abs, new_dur_abs, json.dumps(plan), clip_id),
        )
        await db.commit()
    render_worker.wake()
    await log_job("web", "trim_rerender", f"Queued Clip #{clip_id} GPU re-render with updated bounds ({new_start_abs:.1f}s–{new_end_abs:.1f}s)", ref_id=clip_id)
    return JSONResponse({
        "ok": True,
        "mode": "queued_rerender",
        "start_sec": new_start_abs,
        "end_sec": new_end_abs,
        "duration_sec": new_dur_abs,
        "message": f"Queued full GPU re-render ({new_start_abs:.1f}s–{new_end_abs:.1f}s).",
    })


@router.post("/api/clips/{clip_id}/save")
async def save_clip_for_later(
    clip_id: int,
    title: str = Form(...),
    description: str = Form(""),
    channel_id: str = Form(""),
):
    ch_id = int(channel_id) if channel_id.strip().isdigit() else None
    async with get_db() as db:
        await db.execute(
            """
            UPDATE clips
            SET title = ?, description = ?, channel_id = ?, status = 'saved', updated_at = datetime('now')
            WHERE id = ?
            """,
            (title.strip(), description.strip(), ch_id, clip_id),
        )
        await db.commit()
    await log_job("web", "clip_saved", f"Saved clip #{clip_id} for later use", ref_id=clip_id)
    return RedirectResponse(url="/review", status_code=303)


@router.post("/api/clips/{clip_id}/approve")
async def approve_clip(
    clip_id: int,
    title: str = Form(...),
    description: str = Form(""),
    channel_id: str = Form(""),
    target_platform: str = Form(""),
):
    ch_id = int(channel_id) if channel_id.strip().isdigit() else None
    t_plat = target_platform.strip().lower()
    if t_plat not in ("youtube", "tiktok", "both"):
        t_plat = ""

    async with get_db() as db:
        # Respect campaign's allowed platforms so TikTok-only campaigns NEVER queue to YouTube (and vice versa)
        camp_info = await fetch_one_dict(
            db,
            """
            SELECT c.allowed_platforms
            FROM clips cl JOIN campaigns c ON c.id = cl.campaign_id
            WHERE cl.id = ?
            """,
            (clip_id,),
        )
        camp_plats_low = {
            str(p).strip().lower()
            for p in safe_json_loads(camp_info.get("allowed_platforms") if camp_info else None, [])
            if str(p).strip()
        }
        if "tiktok" in camp_plats_low and "youtube" not in camp_plats_low:
            t_plat = "tiktok"
        elif "youtube" in camp_plats_low and "tiktok" not in camp_plats_low:
            t_plat = "youtube"

        # If user chose "both" (cross-post to YouTube + TikTok on the same dual-platform channel),
        # queue this clip for YouTube and clone a sibling upload row for TikTok!
        if t_plat == "both":
            await db.execute(
                """
                UPDATE clips
                SET title = ?, description = ?, channel_id = ?, target_platform = 'youtube',
                    status = 'approved', updated_at = datetime('now')
                WHERE id = ?
                """,
                (title.strip(), description.strip(), ch_id, clip_id),
            )
            orig = await fetch_one_dict(db, "SELECT * FROM clips WHERE id = ?", (clip_id,))
            if orig:
                await db.execute(
                    """
                    INSERT INTO clips (
                        campaign_id, source_video_id, channel_id, target_platform, title, description,
                        tags_json, hook_text, start_sec, end_sec, duration_sec, viral_score,
                        plan_json, subtitle_path, rendered_path, status
                    )
                    VALUES (?, ?, ?, 'tiktok', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'approved')
                    """,
                    (
                        orig["campaign_id"],
                        orig["source_video_id"],
                        ch_id,
                        title.strip(),
                        description.strip(),
                        orig.get("tags_json", "[]"),
                        orig.get("hook_text", ""),
                        orig["start_sec"],
                        orig["end_sec"],
                        orig["duration_sec"],
                        orig["viral_score"],
                        orig.get("plan_json", "{}"),
                        orig.get("subtitle_path", ""),
                        orig.get("rendered_path", ""),
                    ),
                )
        else:
            await db.execute(
                """
                UPDATE clips
                SET title = ?, description = ?, channel_id = ?, target_platform = ?,
                    status = 'approved', updated_at = datetime('now')
                WHERE id = ?
                """,
                (title.strip(), description.strip(), ch_id, t_plat, clip_id),
            )
        await db.commit()
        # Clean pre-burn cache once clip is approved (keeps final rendered MP4 untouched!)
        try:
            cp = settings.rendered_clips_dir / f"clip_{clip_id}_clean.mp4"
            if cp.exists():
                cp.unlink(missing_ok=True)
            await db.execute("UPDATE clips SET clean_path = '' WHERE id = ?", (clip_id,))
            await db.commit()
        except Exception:
            pass
    upload_worker.wake()
    await log_job(
        "web",
        "clip_approved",
        f"Approved clip #{clip_id} for upload ({t_plat or 'channel default'})",
        ref_id=clip_id,
    )
    return RedirectResponse(url=f"/review?view=uploaded&approved_id={clip_id}", status_code=303)


@router.post("/api/clips/{clip_id}/reject")
async def reject_clip(clip_id: int):
    async with get_db() as db:
        await db.execute(
            "UPDATE clips SET status = 'rejected', updated_at = datetime('now') WHERE id = ?",
            (clip_id,),
        )
        await db.commit()
    await log_job("web", "clip_rejected", f"Rejected clip #{clip_id}", ref_id=clip_id)
    return RedirectResponse(url="/review", status_code=303)


@router.post("/api/clips/{clip_id}/mark-submitted")
async def mark_clip_submitted_manually(clip_id: int, post_url: str = Form("")):
    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).isoformat()
    cleaned_url = post_url.strip()
    async with get_db() as db:
        if cleaned_url.startswith(("http://", "https://")):
            await db.execute(
                """
                UPDATE clips
                SET status = 'submitted', youtube_url = ?, submitted_at = ?, submission_status = 'submitted_manually', updated_at = datetime('now')
                WHERE id = ?
                """,
                (cleaned_url, now_iso, clip_id),
            )
        else:
            await db.execute(
                """
                UPDATE clips
                SET status = 'submitted', submitted_at = ?, submission_status = 'submitted_manually', updated_at = datetime('now')
                WHERE id = ?
                """,
                (now_iso, clip_id),
            )
        await db.commit()
    await log_job("web", "manual_submit_done", f"Marked clip #{clip_id} as manually submitted to Content Rewards", ref_id=clip_id)
    return RedirectResponse(url="/review?view=uploaded", status_code=303)


@router.post("/api/clips/{clip_id}/retry-submit")
async def retry_cr_submit(clip_id: int, background_tasks: BackgroundTasks):
    from modules.cr_submitter import submit_clip_to_content_rewards
    from datetime import datetime, timezone

    async with get_db() as db:
        row = await fetch_one_dict(
            db,
            """
            SELECT cl.id, cl.campaign_id, cl.youtube_url, cl.uploaded_at, c.platform_url AS campaign_url
            FROM clips cl
            JOIN campaigns c ON c.id = cl.campaign_id
            WHERE cl.id = ?
            """,
            (clip_id,),
        )
    if not row or not row.get("youtube_url"):
        raise HTTPException(status_code=400, detail="Clip has no uploaded YouTube URL to submit")

    async def _do_retry() -> None:
        try:
            sub = await submit_clip_to_content_rewards(
                campaign_url=row.get("campaign_url", ""),
                youtube_url=row["youtube_url"],
                uploaded_at_iso=row.get("uploaded_at"),
            )
        except Exception as exc:
            sub = {"submitted": False, "budget_ok": True, "status": "submit_error", "detail": str(exc)[:300]}
        async with get_db() as db:
            new_status = "submitted" if sub.get("submitted") else "uploaded"
            submitted_at = datetime.now(timezone.utc).isoformat() if sub.get("submitted") else None
            await db.execute(
                "UPDATE clips SET status = ?, submitted_at = COALESCE(?, submitted_at), submission_status = ?, updated_at = datetime('now') WHERE id = ?",
                (new_status, submitted_at, f"{sub.get('status')}: {sub.get('detail')}", clip_id),
            )
            await db.commit()
        await log_job(
            "upload_worker",
            "cr_submit_retry",
            f"Clip #{clip_id} CR retry -> {sub.get('status')} ({sub.get('detail')})",
            ref_id=clip_id,
            level="INFO" if sub.get("submitted") else "WARN",
        )

    background_tasks.add_task(_do_retry)
    return RedirectResponse(url="/review?view=uploaded", status_code=303)


# ---------------------------------------------------------------------------
# CHANNELS TAB (5-Channel MVP, scales cleanly to 30+)
# ---------------------------------------------------------------------------
@router.get("/channels", response_class=HTMLResponse)
async def channels_page(request: Request):
    async with get_db() as db:
        channels = await fetch_all_dicts(db, "SELECT * FROM channels ORDER BY id ASC")
        for ch in channels:
            ch["uploads_today"] = await get_channel_uploads_today(db, int(ch["id"]))
            ch["has_urban_vpn"] = bool(_find_urban_vpn_popup_url(Path(ch["profile_dir"]))) if ch.get("profile_dir") else False

    ctx = _base_context(request, "channels")
    ctx["channels"] = channels
    return templates.TemplateResponse(request, "channels.html", ctx)


@router.post("/api/channels/create")
async def create_channel(
    name: str = Form(...),
    platform: str = Form("youtube"),
    niche: str = Form(""),
    proxy_url: str = Form(""),
    daily_limit: int = Form(2),
):
    raw_p = platform.strip().lower()
    plat = raw_p if raw_p in ("youtube", "tiktok", "both") else "youtube"
    prefix = "tt_" if plat == "tiktok" else "ch_"
    async with get_db() as db:
        existing_rows = await fetch_all_dicts(db, "SELECT slot_code FROM channels")
        existing_codes = {r["slot_code"] for r in existing_rows}
        next_num = 1
        while f"{prefix}{next_num:02d}" in existing_codes:
            next_num += 1
        slot_code = f"{prefix}{next_num:02d}"
        profile_dir = settings.profiles_dir / slot_code
        profile_dir.mkdir(parents=True, exist_ok=True)
        await db.execute(
            """
            INSERT INTO channels (slot_code, platform, name, niche, profile_dir, proxy_url, daily_limit, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (slot_code, plat, name.strip(), niche.strip(), str(profile_dir), proxy_url.strip(), daily_limit),
        )
        await db.commit()
    return RedirectResponse(url="/channels", status_code=303)


@router.post("/api/channels/{channel_id}/delete")
async def delete_channel(channel_id: int):
    async with get_db() as db:
        ch = await fetch_one_dict(db, "SELECT slot_code, name FROM channels WHERE id = ?", (channel_id,))
        if not ch:
            raise HTTPException(status_code=404, detail="Channel not found")
        await db.execute("DELETE FROM channels WHERE id = ?", (channel_id,))
        await db.commit()
    await log_job("web", "channel_delete", f"Deleted channel {ch['slot_code']} ({ch['name']})", ref_id=channel_id)
    return RedirectResponse(url="/channels", status_code=303)


@router.post("/api/channels/{channel_id}/update")
async def update_channel(
    channel_id: int,
    name: str = Form(...),
    platform: str = Form("youtube"),
    niche: str = Form(""),
    proxy_url: str = Form(""),
    daily_limit: int = Form(2),
    is_active: str = Form("0"),
):
    raw_p = platform.strip().lower()
    plat = raw_p if raw_p in ("youtube", "tiktok", "both") else "youtube"
    active_int = 1 if is_active in ("1", "true", "on") else 0
    async with get_db() as db:
        await db.execute(
            """
            UPDATE channels
            SET name = ?, platform = ?, niche = ?, proxy_url = ?, daily_limit = ?, is_active = ?
            WHERE id = ?
            """,
            (name.strip(), plat, niche.strip(), proxy_url.strip(), daily_limit, active_int, channel_id),
        )
        await db.commit()
    return RedirectResponse(url="/channels", status_code=303)


@router.post("/api/channels/{channel_id}/open-browser")
async def open_channel_browser(
    channel_id: int,
    background_tasks: BackgroundTasks,
    target: str = Form(""),
):
    async with get_db() as db:
        ch = await fetch_one_dict(db, "SELECT * FROM channels WHERE id = ?", (channel_id,))
        if not ch:
            raise HTTPException(status_code=404, detail="Channel not found")

    t_low = target.strip().lower()
    plat = t_low if t_low in ("youtube", "tiktok") else str(ch.get("platform") or "youtube").strip().lower()
    if plat == "tiktok":
        background_tasks.add_task(open_tiktok_login_browser, ch["profile_dir"], ch.get("proxy_url") or None)
        await log_job("tiktok_uploader", "login_browser", f"Opened isolated TikTok Studio browser for {ch['slot_code']}", ref_id=channel_id)
    else:
        background_tasks.add_task(open_channel_login_browser, ch["profile_dir"], ch.get("proxy_url") or None)
        await log_job("yt_uploader", "login_browser", f"Opened isolated YouTube Studio browser for {ch['slot_code']}", ref_id=channel_id)
    return RedirectResponse(url="/channels", status_code=303)


@router.get("/api/channels/{channel_id}/check-ip")
async def check_channel_ip(channel_id: int):
    async with get_db() as db:
        ch = await fetch_one_dict(db, "SELECT id, slot_code, proxy_url FROM channels WHERE id = ?", (channel_id,))
        if not ch:
            raise HTTPException(status_code=404, detail="Channel not found")
    info = await check_channel_ip_location(ch.get("proxy_url") or None)
    return JSONResponse(info)


@router.get("/tiktok-launch", response_class=HTMLResponse)
async def tiktok_vpn_handoff_page():
    """
    Localhost-only waiting tab opened alongside the Urban VPN extension tab.
    Makes ZERO external network calls (never triggers stale proxy auth popups).
    The moment the user closes the Urban VPN tab and focus returns here, it
    automatically navigates straight to TikTok Studio Upload.
    """
    html = """<!doctype html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <title>Waiting for Urban VPN...</title>
  <style>
    body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
           background:#020617; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; }
    .card { max-width:480px; padding:32px; border-radius:18px; background:#0f172a;
            border:1px solid #334155; text-align:center; box-shadow:0 24px 60px rgba(0,0,0,.55); }
    .badge { display:inline-block; padding:5px 12px; border-radius:999px; background:#083344;
             border:1px solid #06b6d4; color:#67e8f9; font-size:11px; font-weight:800; letter-spacing:.06em; }
    h1 { margin:14px 0 8px; font-size:21px; color:#fff; }
    p { margin:0 0 20px; font-size:14px; color:#94a3b8; line-height:1.5; }
    .btn { display:inline-block; padding:12px 24px; border-radius:12px; background:#0891b2; color:#fff;
           font-weight:700; text-decoration:none; font-size:14px; border:none; cursor:pointer; }
    .btn:hover { background:#06b6d4; }
    .status { margin-top:14px; font-size:12px; color:#34d399; font-weight:600; }
  </style>
</head>
<body>
  <div class="card">
    <span class="badge">URBAN VPN &rarr; TIKTOK STUDIO</span>
    <h1>Turn ON Urban VPN (United States)</h1>
    <p>Switch Urban VPN ON in the other tab, then <strong>close the Urban VPN tab</strong> &mdash; TikTok Studio will open here automatically.</p>
    <a id="go-btn" class="btn" href="https://www.tiktok.com/tiktokstudio/upload">Open TikTok Studio Now &rarr;</a>
    <div id="status" class="status">Waiting for you to close the Urban VPN tab...</div>
  </div>
  <script>
    (function () {
      const TARGET = 'https://www.tiktok.com/tiktokstudio/upload';
      let sawHidden = document.hidden;
      let launched = false;

      function goTikTok() {
        if (launched) return;
        launched = true;
        const st = document.getElementById('status');
        if (st) st.textContent = 'Urban VPN tab closed — opening TikTok Studio...';
        setTimeout(() => { window.location.replace(TARGET); }, 600);
      }

      // If Urban VPN opened as the active foreground tab, this tab starts hidden -> closing VPN tab makes it visible!
      document.addEventListener('visibilitychange', () => {
        if (document.hidden) {
          sawHidden = true;
        } else if (sawHidden) {
          goTikTok();
        }
      });

      // Fallback if user switches/clicks back from Urban VPN tab
      window.addEventListener('blur', () => { sawHidden = true; });
      window.addEventListener('focus', () => {
        if (sawHidden) goTikTok();
      });
    })();
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)
# ---------------------------------------------------------------------------
@router.get("/queue", response_class=HTMLResponse)
async def queue_page(
    request: Request,
    cleaned_mb: float | None = None,
    cleaned_files: int | None = None,
):
    async with get_db() as db:
        clips = await fetch_all_dicts(
            db,
            """
            SELECT cl.*, c.name AS campaign_name, ch.slot_code AS channel_slot
            FROM clips cl
            JOIN campaigns c ON c.id = cl.campaign_id
            LEFT JOIN channels ch ON ch.id = cl.channel_id
            ORDER BY cl.updated_at DESC
            LIMIT 60
            """,
        )
        logs = await fetch_all_dicts(db, "SELECT * FROM job_logs ORDER BY id DESC LIMIT 50")
        counts_rows = await fetch_all_dicts(db, "SELECT status, COUNT(*) AS cnt FROM clips GROUP BY status")
        counts = {r["status"]: r["cnt"] for r in counts_rows}

    ctx = _base_context(request, "queue")
    ctx["clips"] = clips
    ctx["logs"] = logs
    ctx["counts"] = counts
    ctx["encoder"] = detect_video_encoder()
    ctx["storage_stats"] = await asyncio.to_thread(get_storage_stats)
    ctx["cleaned_mb"] = cleaned_mb
    ctx["cleaned_files"] = cleaned_files
    return templates.TemplateResponse(request, "queue.html", ctx)


@router.post("/api/storage/clean-raw")
async def api_clean_raw_downloads():
    """Manually clean completed raw downloads & stale pre-burn caches (transcripts & final clips kept!)."""
    res = await asyncio.to_thread(clean_raw_downloads, mode="manual")
    total_removed = int(res.get("files_deleted", 0)) + int(res.get("clean_caches_deleted", 0))
    mb_freed = float(res.get("mb_freed", 0.0))
    await log_job(
        "web",
        "storage_cleanup",
        f"Manual cleanup freed {mb_freed:.1f} MB ({res['files_deleted']} raw download(s), {res['clean_caches_deleted']} clean cache(s) removed; transcripts & clips kept).",
    )
    return RedirectResponse(
        url=f"/queue?cleaned_mb={mb_freed:.1f}&cleaned_files={total_removed}",
        status_code=303,
    )


@router.post("/api/workers/{worker_name}/{action}")
async def control_worker(worker_name: str, action: str):
    target = render_worker if worker_name == "render" else upload_worker if worker_name == "upload" else None
    if target is None:
        raise HTTPException(status_code=404, detail="Unknown worker")
    if action == "pause":
        target.paused = True
    elif action == "resume":
        target.paused = False
        target.wake()
    elif action == "wake":
        if worker_name == "upload":
            upload_worker.wake(skip_cooldown=True)
        else:
            target.wake()
    return RedirectResponse(url="/queue", status_code=303)


# ---------------------------------------------------------------------------
# LOCAL STORAGE MANAGER (/storage + /api/storage/*)
# ---------------------------------------------------------------------------
@router.get("/storage", response_class=HTMLResponse)
async def storage_page(
    request: Request,
    msg: str | None = None,
    err: str | None = None,
    refresh: int = 0,
):
    snapshot = await asyncio.to_thread(scan_storage, force=bool(refresh))
    ctx = _base_context(request, "storage")
    ctx["storage"] = snapshot
    ctx["render_idle"] = render_worker.is_idle()
    ctx["upload_idle"] = upload_worker.is_idle()
    ctx["msg"] = msg
    ctx["err"] = err
    return templates.TemplateResponse(request, "storage.html", ctx)


@router.get("/api/storage/scan")
async def api_storage_scan(refresh: int = 1):
    snapshot = await asyncio.to_thread(scan_storage, force=bool(refresh))
    snapshot["render_idle"] = render_worker.is_idle()
    snapshot["upload_idle"] = upload_worker.is_idle()
    return JSONResponse(snapshot)


@router.post("/api/storage/clean/{action}")
async def api_storage_clean_action(
    request: Request,
    action: str,
    older_than_days: int | None = Form(default=None),
):
    render_idle = render_worker.is_idle()
    upload_idle = upload_worker.is_idle()

    if action == "raw_sources":
        res = await asyncio.to_thread(clean_raw_sources, only_completed=True)
        label = "Raw Source Videos"
    elif action == "rejected_failed":
        res = await asyncio.to_thread(clean_rejected_failed_clips, min_age_days=0)
        label = "Rejected & Failed Clips"
    elif action == "uploaded":
        res = await asyncio.to_thread(clean_uploaded_clips, older_than_days=older_than_days)
        label = f"Uploaded/Submitted Clips (>{res.get('older_than_days', 7)}d)"
    elif action == "temp_orphans":
        res = await asyncio.to_thread(clean_temp_and_orphans, render_worker_idle=render_idle)
        label = "Temp, Pre-Burn & Orphaned Files"
    elif action == "playwright_cache":
        res = await asyncio.to_thread(clean_playwright_caches, upload_worker_idle=upload_idle)
        label = "Playwright Chromium Caches"
    else:
        raise HTTPException(status_code=404, detail="Unknown cleanup action")

    wants_json = "application/json" in (request.headers.get("accept") or "").lower()
    if not res.get("ok"):
        reason = str(res.get("skipped_reason") or "Cleanup skipped for safety.")
        await log_job("storage_manager", f"clean_{action}_skipped", f"{label}: {reason}", level="WARNING")
        if wants_json:
            return JSONResponse(res, status_code=409)
        return RedirectResponse(url=f"/storage?err={quote_plus(reason)}", status_code=303)

    files_del = int(res.get("files_deleted", 0))
    mb_freed = float(res.get("mb_freed", 0.0))
    invalidate_storage_cache()
    freed_fmt = str(res.get("freed_fmt") or f"{mb_freed:.1f} MB")
    extra_note = f" ({res['skipped_reason']})" if res.get("skipped_reason") else ""
    summary = f"Cleaned {label}: deleted {files_del} file(s), freed {freed_fmt} ({mb_freed:.1f} MB).{extra_note}"
    await log_job("storage_manager", f"clean_{action}", summary)
    if wants_json:
        return JSONResponse({**res, "message": summary})
    return RedirectResponse(url=f"/storage?msg={quote_plus(summary)}", status_code=303)


@router.post("/api/storage/delete-file")
async def api_storage_delete_file(
    request: Request,
    rel_path: str = Form(...),
):
    res = await asyncio.to_thread(
        delete_single_file,
        rel_path,
        render_worker_idle=render_worker.is_idle(),
        upload_worker_idle=upload_worker.is_idle(),
    )
    wants_json = "application/json" in (request.headers.get("accept") or "").lower()
    if not res.get("ok"):
        err_msg = str(res.get("error") or "File could not be deleted.")
        await log_job("storage_manager", "delete_file_blocked", f"Blocked delete ({rel_path}): {err_msg}", level="WARNING")
        if wants_json:
            return JSONResponse(res, status_code=400)
        return RedirectResponse(url=f"/storage?err={quote_plus(err_msg)}", status_code=303)

    invalidate_storage_cache()
    summary = f"Deleted {res['name']} — freed {res['freed_fmt']} ({res['mb_freed']:.1f} MB)."
    await log_job("storage_manager", "delete_file", summary)
    if wants_json:
        return JSONResponse({**res, "message": summary})
    return RedirectResponse(url=f"/storage?msg={quote_plus(summary)}", status_code=303)


@router.post("/api/storage/settings")
async def api_storage_save_settings(
    min_free_disk_gb: float = Form(5.0),
    auto_clean_raw_sources: str | None = Form(default=None),
    auto_clean_rejected_enabled: str | None = Form(default=None),
    auto_clean_rejected_days: int = Form(1),
    auto_clean_uploaded_enabled: str | None = Form(default=None),
    auto_clean_uploaded_days: int = Form(7),
):
    saved = await asyncio.to_thread(
        save_storage_settings,
        min_free_disk_gb=min_free_disk_gb,
        auto_clean_raw_sources=bool(auto_clean_raw_sources),
        auto_clean_rejected_days=auto_clean_rejected_days,
        auto_clean_uploaded_days=auto_clean_uploaded_days,
        auto_clean_rejected_enabled=bool(auto_clean_rejected_enabled),
        auto_clean_uploaded_enabled=bool(auto_clean_uploaded_enabled),
    )
    invalidate_storage_cache()
    msg = (
        f"Saved Auto-Cleanup Rules: Min Free Guard {saved['min_free_disk_gb']} GB | "
        f"Auto-clean raw sources: {'ON' if saved['auto_clean_raw_sources'] else 'OFF'} | "
        f"Rejected: {saved['auto_clean_rejected_days']}d ({'ON' if saved['auto_clean_rejected_enabled'] else 'OFF'}) | "
        f"Uploaded: {saved['auto_clean_uploaded_days']}d ({'ON' if saved['auto_clean_uploaded_enabled'] else 'OFF'})."
    )
    await log_job("storage_manager", "settings_updated", msg)
    return RedirectResponse(url=f"/storage?msg={quote_plus(msg)}", status_code=303)


@router.get("/api/health")
async def health_check():
    return JSONResponse(
        {
            "status": "ok",
            "encoder": detect_video_encoder(),
            "review_pending_count": _get_review_pending_count(),
            "disk": get_quick_disk_summary(),
            "system": get_system_metrics(),
            "render_worker": render_worker.status_dict(),
            "upload_worker": upload_worker.status_dict(),
        }
    )
