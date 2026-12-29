from __future__ import annotations

import asyncio
import json
from typing import Any

from db.database import fetch_one_dict, get_db, log_job, safe_json_loads
from modules.ai_planner import plan_viral_clips
from modules.downloader import (
    BrandAssetsOnlyError,
    DownloadPausedError,
    download_brand_assets,
    download_source_media,
    find_cached_media,
    find_campaign_folder_assets,
    probe_video_metadata,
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
        self.active_source_id: int | None = None
        self.active_clip_id: int | None = None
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
        self.progress_pct = round(max(0.0, min(100.0, float(pct))), 1)
        self.progress_detail = detail
        if stage is not None:
            self.progress_stage = stage
        if source_id is not None:
            self.active_source_id = source_id
        if clip_id is not None:
            self.active_clip_id = clip_id

    def clear_progress(self) -> None:
        self.progress_pct = 0.0
        self.progress_detail = ""
        self.progress_stage = "idle"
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
        return {
            "name": "render_worker",
            "paused": self.paused,
            "current_task": "Paused" if self.paused else self.current_task,
            "progress_pct": 0.0 if self.paused else self.progress_pct,
            "progress_detail": "Paused" if self.paused else self.progress_detail,
            "progress_stage": "paused" if self.paused else self.progress_stage,
            "active_source_id": None if self.paused else self.active_source_id,
            "active_clip_id": None if self.paused else self.active_clip_id,
        }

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

            src_id = int(src["id"])
            campaign_id = int(src["campaign_id"])
            await db.execute("UPDATE source_videos SET status = 'downloading', error_message = '' WHERE id = ?", (src_id,))
            await db.commit()

        try:
            from pathlib import Path
            existing_path = Path(src["local_path"]) if src.get("local_path") else None
            if not (existing_path and existing_path.exists() and existing_path.stat().st_size > 10_000):
                existing_path = find_cached_media(src["source_url"])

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

            async with get_db() as db:
                await db.execute(
                    """
                    UPDATE source_videos
                    SET local_path = ?, title = ?, duration_sec = ?, status = 'transcribing'
                    WHERE id = ?
                    """,
                    (dl_info["local_path"], dl_info["title"], dl_info["duration_sec"], src_id),
                )
                await db.commit()

            existing_transcript = Path(src["transcript_path"]) if src.get("transcript_path") else None
            if not (existing_transcript and existing_transcript.exists() and existing_transcript.stat().st_size > 100):
                from config import settings as _cfg
                candidate_tr = _cfg.transcripts_dir / f"src_{src_id}.json"
                if candidate_tr.exists() and candidate_tr.stat().st_size > 100:
                    existing_transcript = candidate_tr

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
            self.set_progress(5.0, "Gemini selecting viral Shorts & SFX cues...", stage="planning", source_id=src_id, clip_id=None)
            rules = safe_json_loads(src.get("rules_json"), {})
            manual_opts = safe_json_loads(src.get("manual_options_json"), {})
            if manual_opts and manual_opts.get("is_manual_mode"):
                rules = {
                    **rules,
                    **manual_opts,
                    "is_manual_mode": True,
                }
            camp_plats = safe_json_loads(src.get("campaign_platforms"), [])
            if camp_plats:
                rules["allowed_platforms"] = camp_plats
            max_clips_req = max(1, min(12, int(manual_opts.get("max_clips") or 6))) if manual_opts else 6
            planned_clips = await asyncio.to_thread(
                plan_viral_clips,
                transcript_path,
                rules,
                max_clips_req,
                lambda pct, detail: self.set_progress(pct, detail, stage="planning", source_id=src_id),
            )
            self.set_progress(100.0, f"Planned {len(planned_clips)} clips", stage="planning", source_id=src_id)

            async with get_db() as db:
                # Anti-duplicate guard: skip any newly planned clip that heavily overlaps an existing clip on this source
                existing_rows = await db.execute(
                    "SELECT start_sec, end_sec FROM clips WHERE source_video_id = ? AND status != 'rejected'",
                    (src_id,),
                )
                existing_ranges = [(float(r[0]), float(r[1])) for r in await existing_rows.fetchall()]
                inserted_count = 0
                for clip in planned_clips:
                    cs, ce = float(clip["start_sec"]), float(clip["end_sec"])
                    cdur = max(0.1, ce - cs)
                    is_dup = any((max(0.0, min(ce, ee) - max(cs, es)) / cdur) >= 0.45 for es, ee in existing_ranges)
                    if is_dup:
                        continue
                    existing_ranges.append((cs, ce))
                    await db.execute(
                        """
                        INSERT INTO clips (
                            campaign_id, source_video_id, title, description, tags_json,
                            hook_text, start_sec, end_sec, duration_sec, viral_score, plan_json, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'planned')
                        """,
                        (
                            int(src["campaign_id"]),
                            src_id,
                            clip["title"],
                            clip.get("description", ""),
                            json.dumps(clip.get("tags", [])),
                            clip.get("hook_text", ""),
                            cs,
                            ce,
                            float(clip["duration_sec"]),
                            float(clip.get("viral_score", 0.0)),
                            json.dumps(clip),
                        ),
                    )
                    inserted_count += 1
                await db.execute("UPDATE source_videos SET status = 'planned' WHERE id = ?", (src_id,))
                await db.commit()

            detected_style = (planned_clips[0].get("content_style") if planned_clips else "podcast")
            await log_job(
                "render_worker",
                "plan",
                f"Planned {len(planned_clips)} viral clips [style: {detected_style}] from source #{src_id}",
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
                SELECT cl.*, sv.local_path, sv.transcript_path, sv.manual_options_json, c.rules_json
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
            self.set_progress(2.0, "Starting 9:16 render...", stage="rendering", source_id=clip_src_id, clip_id=clip_id)
            await log_job("render_worker", "render", f"Rendering clip #{clip_id}", ref_id=clip_id)
            plan = safe_json_loads(clip.get("plan_json"), {})
            camp_rules = safe_json_loads(clip.get("rules_json"), {})
            manual_opts = safe_json_loads(clip.get("manual_options_json"), {})
            plan["campaign_id"] = clip_camp_id
            plan["logo_position"] = str(camp_rules.get("logo_position") or "top_right")
            plan["requires_logo_or_watermark"] = bool(camp_rules.get("requires_logo_or_watermark", False))
            plan["allow_silence_cuts"] = bool(manual_opts.get("allow_silence_cuts", camp_rules.get("allow_silence_cuts", True)))
            plan["min_clip_seconds"] = int(manual_opts.get("min_clip_seconds") or camp_rules.get("min_clip_seconds") or 15)
            if manual_opts.get("is_manual_mode"):
                plan["is_manual_mode"] = True
                plan["require_bg_music"] = bool(manual_opts.get("require_bg_music", True)) and str(manual_opts.get("music_mode") or "auto") != "none"
                if manual_opts.get("cutting_intensity"):
                    plan["cutting_intensity"] = str(manual_opts["cutting_intensity"])
                if manual_opts.get("framing_mode"):
                    plan["framing_mode"] = str(manual_opts["framing_mode"])
                if manual_opts.get("caption_preset"):
                    st_m = dict(plan.get("sample_style") or {})
                    st_m["caption_style"] = str(manual_opts["caption_preset"])
                    plan["sample_style"] = st_m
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

            rendered_path, subtitle_path = await asyncio.to_thread(
                render_clip,
                clip_id=clip_id,
                source_video_path=clip["local_path"],
                transcript_path=clip["transcript_path"],
                start_sec=float(clip["start_sec"]),
                end_sec=float(clip["end_sec"]),
                plan=plan,
                on_progress=lambda pct, detail: self.set_progress(pct, detail, stage="rendering", source_id=clip_src_id, clip_id=clip_id),
                should_abort=lambda: self._is_aborted(clip_camp_id, clip_src_id),
            )

            async with get_db() as db:
                await db.execute(
                    """
                    UPDATE clips
                    SET rendered_path = ?, subtitle_path = ?, status = 'ready_for_review', updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (str(rendered_path), str(subtitle_path), clip_id),
                )
                await db.commit()

            await log_job("render_worker", "render_done", f"Clip #{clip_id} ready for review", ref_id=clip_id)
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
