from __future__ import annotations

import asyncio
import random
from datetime import datetime, timezone
from typing import Any

from config import settings
from db.database import fetch_all_dicts, fetch_one_dict, get_channel_uploads_today, get_db, log_job, safe_json_loads
from modules.cr_submitter import submit_clip_to_content_rewards
from modules.downloader import cleanup_raw_video
from modules.tiktok_uploader import upload_short_to_tiktok
from modules.yt_uploader import upload_short_to_youtube


class UploadWorker:
    """
    Single-concurrency upload & Content Rewards submission worker:
    - Strictly 1 Playwright Chromium browser at a time.
    - Randomized 15-30 minute delay between uploads.
    - Immediately submits link to Content Rewards within the 30-minute rule.
    - Auto-cleans raw source video once all its clips are finished.
    """

    def __init__(self) -> None:
        self.paused: bool = False
        self.current_task: str = "Idle"
        self.cooldown_until: str | None = None
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._skip_cooldown = False

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def wake(self, *, skip_cooldown: bool = False) -> None:
        if skip_cooldown:
            self._skip_cooldown = True
        self._wake_event.set()

    def status_dict(self) -> dict[str, Any]:
        return {
            "name": "upload_worker",
            "paused": self.paused,
            "current_task": "Paused" if self.paused else self.current_task,
            "cooldown_until": self.cooldown_until,
        }

    async def run_forever(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.clear()
            if self.paused:
                self.current_task = "Paused"
                await self._wait_or_wake(5.0)
                continue

            uploaded = False
            try:
                uploaded = await self._process_next_approved_clip()
            except Exception as exc:
                await log_job("upload_worker", "loop_error", str(exc), level="ERROR")

            if uploaded:
                delay_min = random.uniform(
                    float(settings.upload_delay_min_minutes),
                    float(settings.upload_delay_max_minutes),
                )
                delay_sec = max(10.0, delay_min * 60.0)
                target_ts = datetime.now(timezone.utc).timestamp() + delay_sec
                self.cooldown_until = datetime.fromtimestamp(target_ts, tz=timezone.utc).strftime("%H:%M:%S UTC")
                self.current_task = f"Cooling down ({delay_min:.1f}m until {self.cooldown_until})"
                await log_job(
                    "upload_worker",
                    "cooldown",
                    f"Waiting {delay_min:.1f} minutes before next browser upload",
                )
                self._skip_cooldown = False
                await self._wait_or_wake(delay_sec)
                self.cooldown_until = None
            else:
                self.current_task = "Idle"
                await self._wait_or_wake(8.0)

    async def _wait_or_wake(self, timeout_sec: float) -> None:
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            pass

    async def _pick_eligible_channel(
        self,
        db,
        preferred_channel_id: int | None,
        allowed_platforms: list[str] | None = None,
    ) -> dict[str, Any] | None:
        if preferred_channel_id is not None:
            ch = await fetch_one_dict(db, "SELECT * FROM channels WHERE id = ? AND is_active = 1", (preferred_channel_id,))
            if ch:
                used = await get_channel_uploads_today(db, int(ch["id"]))
                if used < int(ch["daily_limit"]):
                    return ch
                return None

        allowed_low = {str(p).strip().lower() for p in (allowed_platforms or []) if str(p).strip()}
        channels = await fetch_all_dicts(db, "SELECT * FROM channels WHERE is_active = 1 ORDER BY id ASC")
        eligible: list[tuple[int, dict[str, Any]]] = []
        for ch in channels:
            ch_plat = str(ch.get("platform") or "youtube").strip().lower()
            if allowed_low and ch_plat not in allowed_low:
                continue
            used = await get_channel_uploads_today(db, int(ch["id"]))
            if used < int(ch["daily_limit"]):
                eligible.append((used, ch))
        if not eligible:
            return None
        eligible.sort(key=lambda pair: (pair[0], pair[1]["id"]))
        return eligible[0][1]

    async def _maybe_cleanup_source_video(self, source_video_id: int) -> None:
        # Keep raw source videos intact on disk unless user explicitly deletes them in Campaigns.
        return

    async def _process_next_approved_clip(self) -> bool:
        async with get_db() as db:
            candidates = await fetch_all_dicts(
                db,
                """
                SELECT cl.*, c.platform_url AS campaign_url, c.status AS campaign_status, c.allowed_platforms AS campaign_platforms
                FROM clips cl
                JOIN campaigns c ON c.id = cl.campaign_id
                WHERE cl.status = 'approved'
                  AND c.status != 'exhausted'
                ORDER BY cl.id ASC
                LIMIT 20
                """,
            )
            if not candidates:
                return False

            chosen_clip = None
            chosen_channel = None
            for cand in candidates:
                camp_plats = safe_json_loads(cand.get("campaign_platforms"), [])
                ch = await self._pick_eligible_channel(db, cand.get("channel_id"), allowed_platforms=camp_plats)
                if ch is not None:
                    chosen_clip = cand
                    chosen_channel = ch
                    break

            if not chosen_clip or not chosen_channel:
                self.current_task = "Daily channel limits reached"
                return False

            clip_id = int(chosen_clip["id"])
            channel_id = int(chosen_channel["id"])
            await db.execute(
                """
                UPDATE clips
                SET status = 'uploading', channel_id = ?, error_message = '', updated_at = datetime('now')
                WHERE id = ?
                """,
                (channel_id, clip_id),
            )
            await db.commit()

        try:
            ch_platform = str(chosen_channel.get("platform") or "youtube").strip().lower()
            plat_label = "TikTok" if ch_platform == "tiktok" else "YouTube"
            self.current_task = f"Uploading clip #{clip_id} to {chosen_channel['slot_code']} ({plat_label})"
            await log_job(
                "upload_worker",
                "upload",
                f"Uploading clip #{clip_id} to {chosen_channel['name']} ({chosen_channel['slot_code']} • {plat_label})",
                ref_id=clip_id,
            )

            uploader_fn = upload_short_to_tiktok if ch_platform == "tiktok" else upload_short_to_youtube
            youtube_url = await uploader_fn(
                profile_dir=chosen_channel["profile_dir"],
                video_path=chosen_clip["rendered_path"],
                title=chosen_clip["title"],
                description=chosen_clip.get("description", ""),
                proxy_url=chosen_channel.get("proxy_url") or None,
            )

            uploaded_iso = datetime.now(timezone.utc).isoformat()
            async with get_db() as db:
                await db.execute(
                    """
                    UPDATE clips
                    SET youtube_url = ?, uploaded_at = ?, status = 'uploaded', updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (youtube_url, uploaded_iso, clip_id),
                )
                await db.execute(
                    "UPDATE channels SET last_upload_at = ? WHERE id = ?",
                    (uploaded_iso, channel_id),
                )
                await db.commit()

            await log_job("upload_worker", "upload_done", f"Uploaded clip #{clip_id}: {youtube_url}", ref_id=clip_id)

            # Immediately submit to Content Rewards within the 30-minute rule
            # Isolated try/except so a CR submission hiccup NEVER overwrites a successful YouTube upload as 'failed'
            self.current_task = f"Submitting clip #{clip_id} to Content Rewards"
            try:
                sub_result = await submit_clip_to_content_rewards(
                    campaign_url=chosen_clip.get("campaign_url", ""),
                    youtube_url=youtube_url,
                    uploaded_at_iso=uploaded_iso,
                )
            except Exception as sub_exc:
                sub_result = {
                    "submitted": False,
                    "budget_ok": True,
                    "status": "submit_error",
                    "detail": str(sub_exc)[:300],
                }

            async with get_db() as db:
                if not sub_result.get("budget_ok", True):
                    await db.execute(
                        "UPDATE campaigns SET status = 'exhausted', last_checked_at = datetime('now') WHERE id = ?",
                        (int(chosen_clip["campaign_id"]),),
                    )
                new_status = "submitted" if sub_result.get("submitted") else "uploaded"
                submitted_at = datetime.now(timezone.utc).isoformat() if sub_result.get("submitted") else None
                await db.execute(
                    """
                    UPDATE clips
                    SET status = ?, submitted_at = ?, submission_status = ?, updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (new_status, submitted_at, f"{sub_result.get('status')}: {sub_result.get('detail')}", clip_id),
                )
                await db.commit()

            await log_job(
                "upload_worker",
                "cr_submit",
                f"Clip #{clip_id} CR submission -> {sub_result.get('status')} ({sub_result.get('detail')})",
                ref_id=clip_id,
                level="INFO" if sub_result.get("submitted") else "WARN",
            )

            await self._maybe_cleanup_source_video(int(chosen_clip["source_video_id"]))
            return True
        except Exception as exc:
            async with get_db() as db:
                await db.execute(
                    "UPDATE clips SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ?",
                    (str(exc)[:500], clip_id),
                )
                await db.commit()
            await log_job("upload_worker", "upload_failed", f"Clip #{clip_id} failed: {exc}", ref_id=clip_id, level="ERROR")
            return False


upload_worker = UploadWorker()
