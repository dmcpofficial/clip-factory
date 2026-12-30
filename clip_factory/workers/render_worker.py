from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from config import settings
from db.database import fetch_one_dict, get_db, log_job, safe_json_loads
from modules.ai_planner import analyze_source_for_auto_settings, plan_viral_clips
from modules.downloader import (
    BrandAssetsOnlyError,
    DownloadPausedError,
    download_brand_assets,
    download_clip_slice,
    download_source_media,
    extract_media_id,
    find_cached_media,
    find_campaign_folder_assets,
    probe_video_metadata,
)
from modules.storage_cleaner import clean_raw_downloads
from modules.storage_manager import (
    check_low_disk_guard,
    clean_raw_sources,
    get_storage_settings,
    run_idle_auto_cleanup,
)
from modules.transcriber import TranscriptionAbortedError, transcribe_video
from modules.video_renderer import RenderAbortedError, render_clip


class RenderWorker:
    """Single-concurrency pipeline worker: downloads, transcribes, plans, and renders 1 clip at a time."""

    def __init__(self) -> None:
        self.paused: bool = False
        self.current_task: str = "Idle"
        self.progress_pct: float = 0.0
        self.progress_detail: str = ""
        self.progress_stage: str = "idle"
        self.stage_pcts: dict[str, float] = {
            "download": 0.0,
            "transcribe": 0.0,
            "face_track": 0.0,
            "render": 0.0,
        }
        self.active_source_id: int | None = None
        self.active_clip_id: int | None = None
        self._last_auto_clean_ts: float = 0.0
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._paused_campaigns: set[int] = set()
        self._deleted_campaigns: set[int] = set()
        self._deleted_sources: set[int] = set()

    def abort_source(self, source_id: int) -> None:
        self._deleted_sources.add(int(source_id))

    def abort_campaign(self, campaign_id: int) -> None:
        cid = int(campaign_id)
        self._paused_campaigns.add(cid)
        self._deleted_campaigns.add(cid)

    def set_progress(
        self,
        pct: float,
        detail: str = "",
        stage: str | None = None,
        source_id: int | None = None,
        clip_id: int | None = None,
    ) -> None:
        clamped = round(max(0.0, min(100.0, float(pct))), 1)
        self.progress_pct = clamped
        self.progress_detail = detail
        if stage is not None:
            self.progress_stage = stage
            if stage == "downloading":
                self.stage_pcts["download"] = clamped
            elif stage == "transcribing":
                self.stage_pcts["download"] = 100.0
                self.stage_pcts["transcribe"] = clamped
            elif stage == "planning":
                self.stage_pcts["download"] = 100.0
                self.stage_pcts["transcribe"] = 100.0
            elif stage == "face_track":
                self.stage_pcts["download"] = 100.0
                self.stage_pcts["transcribe"] = 100.0
                self.stage_pcts["face_track"] = clamped
            elif stage == "rendering" or stage == "render":
                self.stage_pcts["download"] = 100.0
                self.stage_pcts["transcribe"] = 100.0
                self.stage_pcts["face_track"] = 100.0
                self.stage_pcts["render"] = clamped
        if source_id is not None:
            self.active_source_id = source_id
        if clip_id is not None:
            self.active_clip_id = clip_id

    def clear_progress(self) -> None:
        self.progress_pct = 0.0
        self.progress_detail = ""
        self.progress_stage = "idle"
        self.stage_pcts = {"download": 0.0, "transcribe": 0.0, "face_track": 0.0, "render": 0.0}
        self.active_source_id = None
        self.active_clip_id = None

    def pause_campaign(self, campaign_id: int) -> None:
        self._paused_campaigns.add(int(campaign_id))

    def resume_campaign(self, campaign_id: int) -> None:
        self._paused_campaigns.discard(int(campaign_id))
        self.wake()

    def _is_aborted(self, campaign_id: int, source_id: int | None = None) -> bool:
        if self.paused or self._stop_event.is_set():
            return True
        if int(campaign_id) in self._paused_campaigns or int(campaign_id) in self._deleted_campaigns:
            return True
        if source_id is not None and int(source_id) in self._deleted_sources:
            return True
        return False

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def wake(self) -> None:
        self._wake_event.set()

    def status_dict(self) -> dict[str, Any]:
        stage_labels = {
            "downloading": "Download",
            "transcribing": "Transcribe",
            "planning": "AI Plan",
            "face_track": "Face Track",
            "rendering": "Render",
            "render": "Render",
            "paused": "Paused",
            "idle": "Idle",
        }
        cur_stage = "paused" if self.paused else self.progress_stage
        return {
            "name": "render_worker",
            "paused": self.paused,
            "current_task": "Paused" if self.paused else self.current_task,
            "progress_pct": 0.0 if self.paused else self.progress_pct,
            "progress_detail": "Paused" if self.paused else self.progress_detail,
            "progress_stage": cur_stage,
            "stage_label": stage_labels.get(cur_stage, "Working"),
            "stages": {k: (0.0 if self.paused else v) for k, v in self.stage_pcts.items()},
            "active_source_id": None if self.paused else self.active_source_id,
            "active_clip_id": None if self.paused else self.active_clip_id,
        }

    def is_idle(self) -> bool:
        return (
            self.progress_stage == "idle"
            and self.active_source_id is None
            and self.active_clip_id is None
            and self.current_task in ("Idle", "Paused")
        )

    async def _enforce_low_disk_guard(self, operation: str) -> bool:
        """Pause Render Worker cleanly if free disk space is below MIN_FREE_DISK_GB."""
        try:
            is_low, info = await asyncio.to_thread(check_low_disk_guard)
        except Exception:
            return False
        if not is_low:
            return False
        self.paused = True
        self.clear_progress()
        self.current_task = f"Paused (Low Disk: {info['free_gb']:.1f} GB)"
        await log_job(
            "render_worker",
            "low_disk_guard",
            (
                f"Low disk guard paused Render Worker before {operation}: "
                f"{info['free_gb']:.1f} GB free on {info['drive']} "
                f"(minimum required: {info['min_free_disk_gb']:.1f} GB). "
                f"Open Storage Manager (/storage) to free space, then resume."
            ),
            level="WARNING",
        )
        return True

    async def _maybe_run_auto_cleanup(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_auto_clean_ts) < 1800.0:
            return
        self._last_auto_clean_ts = now
        try:
            res = await asyncio.to_thread(run_idle_auto_cleanup, render_worker_idle=self.is_idle())
            if res.get("bytes_freed", 0) > 0:
                await log_job(
                    "render_worker",
                    "auto_cleanup",
                    f"Auto-cleanup freed {res['mb_freed']} MB ({res['summary']}; transcripts & active clips kept).",
                )
        except Exception:
            pass

    async def run_forever(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.clear()
            if self.paused:
                self.current_task = "Paused"
                await self._wait_or_wake(5.0)
                continue

            did_work = False
            try:
                did_work = await self._process_next_source_video()
                if not did_work:
                    did_work = await self._process_next_planned_clip()
            except Exception as exc:
                await log_job("render_worker", "loop_error", str(exc), level="ERROR")

            if not did_work:
                self.current_task = "Idle"
                self.clear_progress()
                await self._maybe_run_auto_cleanup(force=False)
                await self._wait_or_wake(6.0)

    async def _wait_or_wake(self, timeout_sec: float) -> None:
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            pass

    async def _process_next_source_video(self) -> bool:
        async with get_db() as db:
            src = await fetch_one_dict(
                db,
                """
                SELECT sv.*, c.rules_json, c.name AS campaign_name, c.allowed_platforms AS campaign_platforms
                FROM source_videos sv
                JOIN campaigns c ON c.id = sv.campaign_id
                WHERE sv.status = 'pending' AND c.status != 'paused'
                ORDER BY CASE WHEN sv.local_path != '' THEN 0 ELSE 1 END, sv.id ASC
                LIMIT 1
                """,
            )
            if not src:
                return False

            if await self._enforce_low_disk_guard("download"):
                return False

            src_id = int(src["id"])
            campaign_id = int(src["campaign_id"])
            await db.execute("UPDATE source_videos SET status = 'downloading', error_message = '' WHERE id = ?", (src_id,))
            await db.commit()

        try:
            from pathlib import Path
            from config import settings as _cfg

            existing_path = Path(src["local_path"]) if src.get("local_path") else None
            if not (existing_path and existing_path.exists() and existing_path.stat().st_size > 10_000):
                existing_path = find_cached_media(src["source_url"])

            canonical_mid = str(src.get("media_id") or extract_media_id(src["source_url"]) or "")
            existing_transcript = Path(src["transcript_path"]) if src.get("transcript_path") else None
            if not (existing_transcript and existing_transcript.exists() and existing_transcript.stat().st_size > 100):
                candidate_tr = _cfg.transcripts_dir / f"src_{src_id}.json"
                if candidate_tr.exists() and candidate_tr.stat().st_size > 100:
                    existing_transcript = candidate_tr
            if not (existing_transcript and existing_transcript.exists() and existing_transcript.stat().st_size > 100) and canonical_mid:
                mid_safe = "".join(c for c in canonical_mid if c.isalnum() or c in ("_", "-"))[:64]
                mid_tr = _cfg.transcripts_dir / f"{mid_safe}.json"
                if mid_tr.exists() and mid_tr.stat().st_size > 100:
                    existing_transcript = mid_tr
                else:
                    async with get_db() as db:
                        prev_row = await fetch_one_dict(
                            db,
                            """
                            SELECT transcript_path FROM source_videos
                            WHERE media_id = ? AND transcript_path != ''
                            ORDER BY id DESC LIMIT 1
                            """,
                            (canonical_mid,),
                        )
                    if prev_row and prev_row.get("transcript_path"):
                        prev_p = Path(str(prev_row["transcript_path"]))
                        if prev_p.exists() and prev_p.stat().st_size > 100:
                            existing_transcript = prev_p

            # Fast Re-Clip path: if we ALREADY have a saved transcript, NEVER re-download the full source video!
            # Go straight to Gemini planning and download only 30-55s clip slices on demand during rendering.
            if existing_path and existing_path.exists() and existing_path.stat().st_size > 10_000:
                meta = await asyncio.to_thread(probe_video_metadata, existing_path)
                dl_info = {
                    "local_path": str(existing_path),
                    "title": src.get("title") or existing_path.stem,
                    "duration_sec": float(src.get("duration_sec") or meta["duration_sec"] or 0.0),
                }
                await log_job(
                    "render_worker",
                    "download_skip",
                    f"Reusing cached video for source #{src_id}: {existing_path.name}",
                    ref_id=src_id,
                )
            elif existing_transcript and existing_transcript.exists() and existing_transcript.stat().st_size > 100:
                dl_info = {
                    "local_path": "",
                    "title": src.get("title") or f"source_{src_id}",
                    "duration_sec": float(src.get("duration_sec") or 0.0),
                }
                await log_job(
                    "render_worker",
                    "download_skip",
                    f"Re-Clip: reusing saved transcript for source #{src_id} (skipping full download — sending straight to Gemini)",
                    ref_id=src_id,
                )
            else:
                self.current_task = f"Downloading source #{src_id}"
                self.set_progress(0.0, "Starting download...", stage="downloading", source_id=src_id, clip_id=None)
                await log_job("render_worker", "download", f"Downloading {src['source_url']}", ref_id=src_id)
                dl_info = await asyncio.to_thread(
                    download_source_media,
                    src["source_url"],
                    src_id,
                    lambda: self._is_aborted(campaign_id, src_id),
                    lambda pct, detail: self.set_progress(pct, detail, stage="downloading", source_id=src_id),
                    campaign_id,
                )

            if self._is_aborted(campaign_id, src_id):
                raise DownloadPausedError("Paused before transcription")

            canonical_mid = str(src.get("media_id") or extract_media_id(src["source_url"]) or "")
            async with get_db() as db:
                await db.execute(
                    """
                    UPDATE source_videos
                    SET local_path = ?, title = ?, duration_sec = ?, media_id = ?, status = 'transcribing'
                    WHERE id = ?
                    """,
                    (dl_info["local_path"], dl_info["title"], dl_info["duration_sec"], canonical_mid, src_id),
                )
                await db.commit()

            if existing_transcript and existing_transcript.exists() and existing_transcript.stat().st_size > 100:
                transcript_path = existing_transcript
                await log_job(
                    "render_worker",
                    "transcribe_skip",
                    f"Reusing saved transcript for source #{src_id}: {transcript_path.name}",
                    ref_id=src_id,
                )
            else:
                self.current_task = f"Transcribing source #{src_id}"
                self.set_progress(1.0, "Preparing audio...", stage="transcribing", source_id=src_id, clip_id=None)
                await log_job("render_worker", "transcribe", f"Transcribing {dl_info['title']}", ref_id=src_id)
                transcript_path = await asyncio.to_thread(
                    transcribe_video,
                    dl_info["local_path"],
                    src_id,
                    lambda pct, detail: self.set_progress(pct, detail, stage="transcribing", source_id=src_id),
                    lambda: self._is_aborted(campaign_id, src_id),
                    str(dl_info.get("title") or src.get("title") or ""),
                    canonical_mid,
                )

            if self._is_aborted(campaign_id, src_id):
                raise TranscriptionAbortedError("Paused or deleted after transcription")

            async with get_db() as db:
                await db.execute(
                    "UPDATE source_videos SET transcript_path = ?, status = 'transcribed' WHERE id = ?",
                    (str(transcript_path), src_id),
                )
                await db.commit()

            self.current_task = f"AI planning clips for source #{src_id}"
            self.set_progress(5.0, "Analyzing video style & selecting viral Shorts...", stage="planning", source_id=src_id, clip_id=None)
            rules = safe_json_loads(src.get("rules_json"), {})
            manual_opts = safe_json_loads(src.get("manual_options_json"), {})
            req_p = str(src.get("requested_preset") or manual_opts.get("requested_preset") or "auto").strip().lower()
            req_m = str(src.get("requested_mood") or manual_opts.get("requested_mood") or "auto").strip().lower()
            req_md = str(src.get("requested_mode") or manual_opts.get("requested_mode") or "auto").strip().lower()

            if manual_opts and manual_opts.get("is_manual_mode"):
                # Auto-Analyze Engine: inspect video title + full transcript BEFORE cutting clips
                self.set_progress(10.0, "Gemini Auto-Analyzing Preset / Mood / Mode...", stage="planning", source_id=src_id)
                auto_res = await asyncio.to_thread(
                    analyze_source_for_auto_settings,
                    str(dl_info.get("title") or src.get("title") or ""),
                    transcript_path,
                    requested_preset=req_p,
                    requested_mood=req_m,
                    requested_mode=req_md,
                )
                res_p = auto_res["resolved_preset"]
                res_m = auto_res["resolved_mood"]
                res_md = auto_res["resolved_mode"]
                reason = auto_res.get("reasoning", "")

                async with get_db() as db:
                    await db.execute(
                        """
                        UPDATE source_videos
                        SET resolved_preset = ?, resolved_mood = ?, resolved_mode = ?, auto_analysis_reason = ?
                        WHERE id = ?
                        """,
                        (res_p, res_m, res_md, reason, src_id),
                    )
                    await db.commit()

                await log_job(
                    "render_worker",
                    "auto_analyze",
                    f"Auto-analyzed source #{src_id} -> Preset: {res_p} | Mood: {res_m} | Mode: {res_md}"
                    + (f" ({reason})" if reason else ""),
                    ref_id=src_id,
                )

                rules = {
                    **rules,
                    **manual_opts,
                    "is_manual_mode": True,
                    "requested_preset": req_p,
                    "requested_mood": req_m,
                    "requested_mode": req_md,
                    "resolved_preset": res_p,
                    "resolved_mood": res_m,
                    "resolved_mode": res_md,
                }
            camp_plats = safe_json_loads(src.get("campaign_platforms"), [])
            if camp_plats:
                rules["allowed_platforms"] = camp_plats
            # Cross-source Duplicate Guard: gather already-clipped timestamp ranges across ANY source sharing this YouTube/media ID!
            async with get_db() as db:
                if canonical_mid:
                    dup_cur = await db.execute(
                        """
                        SELECT cl.start_sec, cl.end_sec
                        FROM clips cl
                        JOIN source_videos sv2 ON sv2.id = cl.source_video_id
                        WHERE (cl.source_video_id = ? OR sv2.media_id = ?)
                          AND cl.status != 'rejected'
                        """,
                        (src_id, canonical_mid),
                    )
                else:
                    dup_cur = await db.execute(
                        "SELECT start_sec, end_sec FROM clips WHERE source_video_id = ? AND status != 'rejected'",
                        (src_id,),
                    )
                existing_ranges = [(float(r[0]), float(r[1])) for r in await dup_cur.fetchall()]

            max_clips_req = max(1, min(12, int(manual_opts.get("max_clips") or 6))) if manual_opts else 6
            planned_clips = await asyncio.to_thread(
                plan_viral_clips,
                transcript_path,
                rules,
                max_clips_req,
                lambda pct, detail: self.set_progress(pct, detail, stage="planning", source_id=src_id),
                str(dl_info.get("title") or src.get("title") or ""),
                existing_ranges,
            )
            self.set_progress(100.0, f"Planned {len(planned_clips)} clips", stage="planning", source_id=src_id)

            async with get_db() as db:
                inserted_count = 0
                skipped_dups = 0
                preset_channel_id = manual_opts.get("target_channel_id") if isinstance(manual_opts, dict) else None
                for clip in planned_clips:
                    cs, ce = float(clip["start_sec"]), float(clip["end_sec"])
                    cdur = max(0.1, ce - cs)
                    is_dup = any((max(0.0, min(ce, ee) - max(cs, es)) / cdur) >= 0.40 for es, ee in existing_ranges)
                    if is_dup:
                        skipped_dups += 1
                        continue
                    existing_ranges.append((cs, ce))
                    await db.execute(
                        """
                        INSERT INTO clips (
                            campaign_id, source_video_id, channel_id, title, description, tags_json,
                            hook_text, start_sec, end_sec, duration_sec, viral_score, plan_json,
                            requested_preset, requested_mood, requested_mode,
                            resolved_preset, resolved_mood, resolved_mode,
                            status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'planned')
                        """,
                        (
                            int(src["campaign_id"]),
                            src_id,
                            int(preset_channel_id) if preset_channel_id else None,
                            clip["title"],
                            clip.get("description", ""),
                            json.dumps(clip.get("tags", [])),
                            clip.get("hook_banner_text") or clip.get("hook_text", ""),
                            cs,
                            ce,
                            float(clip["duration_sec"]),
                            float(clip.get("viral_score", 0.0)),
                            json.dumps(clip),
                            str(clip.get("requested_preset") or ""),
                            str(clip.get("requested_mood") or ""),
                            str(clip.get("requested_mode") or ""),
                            str(clip.get("resolved_preset") or ""),
                            str(clip.get("resolved_mood") or ""),
                            str(clip.get("resolved_mode") or ""),
                        ),
                    )
                    inserted_count += 1
                await db.execute("UPDATE source_videos SET status = 'planned' WHERE id = ?", (src_id,))
                await db.commit()

            detected_style = (planned_clips[0].get("content_style") if planned_clips else "podcast")
            dup_note = f" (skipped {skipped_dups} overlapping duplicate(s) for {canonical_mid})" if skipped_dups else ""
            await log_job(
                "render_worker",
                "plan",
                f"Planned {inserted_count} viral clips [style: {detected_style}] from source #{src_id}{dup_note}",
                ref_id=src_id,
            )
            return True
        except BrandAssetsOnlyError as exc:
            # Link turned out to be a Logo / Image folder (0 videos) — auto-attach to campaign brand assets and remove from video queue!
            self.clear_progress()
            async with get_db() as db:
                camp_row = await fetch_one_dict(db, "SELECT rules_json FROM campaigns WHERE id = ?", (campaign_id,))
                camp_rules = safe_json_loads(camp_row.get("rules_json") if camp_row else None, {})
                b_urls = list(dict.fromkeys([*(camp_rules.get("brand_asset_urls") or []), str(src["source_url"])]))
                camp_rules["brand_asset_urls"] = b_urls
                camp_rules["requires_logo_or_watermark"] = True
                await db.execute("UPDATE campaigns SET rules_json = ? WHERE id = ?", (json.dumps(camp_rules), campaign_id))
                await db.execute("DELETE FROM source_videos WHERE id = ?", (src_id,))
                await db.commit()
            await log_job("render_worker", "brand_assets_auto_routed", str(exc), ref_id=campaign_id)
            return True
        except (DownloadPausedError, TranscriptionAbortedError):
            was_deleted = (src_id in self._deleted_sources) or (campaign_id in self._deleted_campaigns)
            self.clear_progress()
            if not was_deleted:
                async with get_db() as db:
                    await db.execute(
                        "UPDATE source_videos SET status = 'pending', error_message = '' WHERE id = ?",
                        (src_id,),
                    )
                    await db.commit()
                await log_job("render_worker", "paused", f"Paused source #{src_id} (resumable)", ref_id=src_id)
            else:
                await log_job("render_worker", "aborted", f"Aborted deleted source #{src_id} immediately", ref_id=src_id)
            return False
        except Exception as exc:
            async with get_db() as db:
                await db.execute(
                    "UPDATE source_videos SET status = 'failed', error_message = ? WHERE id = ?",
                    (str(exc)[:500], src_id),
                )
                await db.commit()
            await log_job("render_worker", "source_failed", f"Source #{src_id} failed: {exc}", ref_id=src_id, level="ERROR")
            return True

    async def _process_next_planned_clip(self) -> bool:
        async with get_db() as db:
            clip = await fetch_one_dict(
                db,
                """
                SELECT cl.*, sv.source_url, sv.local_path, sv.transcript_path, sv.manual_options_json, c.rules_json
                FROM clips cl
                JOIN source_videos sv ON sv.id = cl.source_video_id
                JOIN campaigns c ON c.id = cl.campaign_id
                WHERE cl.status = 'planned' AND c.status != 'paused'
                ORDER BY cl.viral_score DESC, cl.id ASC
                LIMIT 1
                """,
            )
            if not clip:
                return False

            if await self._enforce_low_disk_guard("render"):
                return False

            clip_id = int(clip["id"])
            await db.execute(
                "UPDATE clips SET status = 'rendering', error_message = '', updated_at = datetime('now') WHERE id = ?",
                (clip_id,),
            )
            await db.commit()

        try:
            clip_src_id = int(clip["source_video_id"])
            clip_camp_id = int(clip["campaign_id"])
            self.current_task = f"Rendering clip #{clip_id}: {clip['title'][:36]}"
            self.stage_pcts = {"download": 100.0, "transcribe": 100.0, "face_track": 0.0, "render": 0.0}
            self.set_progress(2.0, "Starting Face Track & 9:16 render...", stage="face_track", source_id=clip_src_id, clip_id=clip_id)
            await log_job("render_worker", "render", f"Rendering clip #{clip_id}", ref_id=clip_id)
            plan = safe_json_loads(clip.get("plan_json"), {})
            camp_rules = safe_json_loads(clip.get("rules_json"), {})
            manual_opts = safe_json_loads(clip.get("manual_options_json"), {})
            plan["campaign_id"] = clip_camp_id
            plan["logo_position"] = str(camp_rules.get("logo_position") or "top_right")
            plan["requires_logo_or_watermark"] = bool(camp_rules.get("requires_logo_or_watermark", False))
            plan["allow_silence_cuts"] = bool(manual_opts.get("allow_silence_cuts", camp_rules.get("allow_silence_cuts", True)))
            if "enable_depth_layer" not in plan and "enable_depth_layer" in manual_opts:
                plan["enable_depth_layer"] = bool(manual_opts["enable_depth_layer"])
            plan["min_clip_seconds"] = int(manual_opts.get("min_clip_seconds") or camp_rules.get("min_clip_seconds") or 15)
            if manual_opts.get("is_manual_mode"):
                plan["is_manual_mode"] = True
                if manual_opts.get("speed_factor") and not plan.get("speed_factor"):
                    plan["speed_factor"] = float(manual_opts["speed_factor"])
                if manual_opts.get("framing_mode") and not plan.get("framing_mode"):
                    plan["framing_mode"] = str(manual_opts["framing_mode"])
                if manual_opts.get("channel_preset") and not plan.get("resolved_preset"):
                    plan["channel_preset"] = str(manual_opts["channel_preset"])
            # Always prioritize the clip's own resolved Preset / Mood / Mode columns (supports per-clip Auto & Re-render!)
            if clip.get("resolved_preset"):
                plan["resolved_preset"] = str(clip["resolved_preset"])
            if clip.get("resolved_mood"):
                plan["resolved_mood"] = str(clip["resolved_mood"])
            if clip.get("resolved_mode"):
                plan["resolved_mode"] = str(clip["resolved_mode"])
            dvs = camp_rules.get("doc_visual_style") if isinstance(camp_rules.get("doc_visual_style"), dict) else {}
            if dvs.get("framing_mode"):
                plan.setdefault("framing_mode", dvs["framing_mode"])
            if camp_rules.get("sample_style") and not plan.get("sample_style"):
                plan["sample_style"] = camp_rules["sample_style"]
            if camp_rules.get("no_clickbait"):
                plan["no_clickbait"] = True

            # If campaign has brand_asset_urls (logo/watermark link) not yet downloaded, fetch them before rendering!
            brand_urls = list(camp_rules.get("brand_asset_urls") or [])
            if brand_urls:
                existing_assets = find_campaign_folder_assets(clip["local_path"], campaign_id=clip_camp_id)
                if not existing_assets.get("logo_path"):
                    try:
                        await asyncio.to_thread(download_brand_assets, brand_urls, clip_camp_id)
                    except Exception:
                        pass

            # If raw source video was auto-cleaned on a Re-Clip, fetch ONLY this clip's 30-55s slice!
            from pathlib import Path as _Path
            effective_src_path = str(clip.get("local_path") or "").strip()
            temp_slice_path: _Path | None = None
            video_time_offset = 0.0
            if not (effective_src_path and _Path(effective_src_path).exists() and _Path(effective_src_path).stat().st_size > 10_000):
                cached_p = find_cached_media(str(clip.get("source_url") or ""))
                if cached_p and cached_p.exists() and cached_p.stat().st_size > 10_000:
                    effective_src_path = str(cached_p)
                else:
                    self.set_progress(1.0, "Downloading clip slice...", stage="download", source_id=clip_src_id, clip_id=clip_id)
                    await log_job(
                        "render_worker",
                        "download_slice",
                        f"Downloading only {float(clip['start_sec']):.1f}s–{float(clip['end_sec']):.1f}s slice for clip #{clip_id}",
                        ref_id=clip_id,
                    )
                    temp_slice_path, video_time_offset = await asyncio.to_thread(
                        download_clip_slice,
                        str(clip.get("source_url") or ""),
                        clip_id,
                        float(clip["start_sec"]),
                        float(clip["end_sec"]),
                        lambda pct, detail: self.set_progress(pct, detail, stage="download", source_id=clip_src_id, clip_id=clip_id),
                        lambda: self._is_aborted(clip_camp_id, clip_src_id),
                    )
                    effective_src_path = str(temp_slice_path)

            try:
                rendered_path, subtitle_path = await asyncio.to_thread(
                    render_clip,
                    clip_id=clip_id,
                    source_video_path=effective_src_path,
                    transcript_path=clip["transcript_path"],
                    start_sec=float(clip["start_sec"]),
                    end_sec=float(clip["end_sec"]),
                    plan=plan,
                    on_stage_progress=lambda stg, pct, detail: self.set_progress(
                        pct, detail, stage=stg, source_id=clip_src_id, clip_id=clip_id
                    ),
                    should_abort=lambda: self._is_aborted(clip_camp_id, clip_src_id),
                    video_time_offset=video_time_offset,
                )
            finally:
                if temp_slice_path and temp_slice_path.exists():
                    temp_slice_path.unlink(missing_ok=True)

            clean_p_str = str(plan.get("clean_path") or "")
            rendered_dur = float(plan.get("rendered_duration_sec") or clip["duration_sec"])
            async with get_db() as db:
                await db.execute(
                    """
                    UPDATE clips
                    SET rendered_path = ?, subtitle_path = ?, clean_path = ?,
                        plan_json = ?, duration_sec = ?, hook_text = ?,
                        status = 'ready_for_review', updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (
                        str(rendered_path),
                        str(subtitle_path),
                        clean_p_str,
                        json.dumps(plan),
                        rendered_dur,
                        str(plan.get("hook_banner_text") or clip.get("hook_text") or ""),
                        clip_id,
                    ),
                )
                await db.commit()

            await log_job("render_worker", "render_done", f"Clip #{clip_id} ready for review", ref_id=clip_id)
            try:
                st_cfg = await asyncio.to_thread(get_storage_settings)
                if st_cfg.get("auto_clean_raw_sources"):
                    r_raw = await asyncio.to_thread(clean_raw_sources, only_completed=True)
                    if r_raw.get("bytes_freed", 0) > 0:
                        await log_job(
                            "render_worker",
                            "auto_cleanup",
                            f"Auto-cleaned {r_raw['files_deleted']} completed raw source video(s) ({r_raw['mb_freed']} MB freed; transcripts kept).",
                        )
            except Exception:
                pass
            return True
        except RenderAbortedError:
            was_deleted = (clip_src_id in self._deleted_sources) or (clip_camp_id in self._deleted_campaigns)
            self.clear_progress()
            if not was_deleted:
                async with get_db() as db:
                    await db.execute(
                        "UPDATE clips SET status = 'planned', error_message = '', updated_at = datetime('now') WHERE id = ?",
                        (clip_id,),
                    )
                    await db.commit()
                await log_job("render_worker", "paused", f"Paused render of clip #{clip_id}", ref_id=clip_id)
            else:
                await log_job("render_worker", "aborted", f"Aborted deleted clip #{clip_id} immediately", ref_id=clip_id)
            return False
        except Exception as exc:
            async with get_db() as db:
                await db.execute(
                    "UPDATE clips SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ?",
                    (str(exc)[:500], clip_id),
                )
                await db.commit()
            await log_job("render_worker", "render_failed", f"Clip #{clip_id} failed: {exc}", ref_id=clip_id, level="ERROR")
            return True


render_worker = RenderWorker()
