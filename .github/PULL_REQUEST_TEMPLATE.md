## Summary
- Describe what this PR changes and why.

## Area Changed
- [ ] Quick Clip / Growth Mode (`/manual`)
- [ ] Pro Video / Audio Engine (`speaker_tracker.py`, `video_renderer.py`, `subtitle_builder.py`)
- [ ] AI Planner & Proofreader (`ai_planner.py`)
- [ ] Review Queue & Fast Re-burn (`/review`)
- [ ] Channels / YouTube / TikTok Uploader (`/channels`)
- [ ] Content Rewards Analyzer (`/campaigns`)
- [ ] Workers, Progress & Storage Cleanup (`/queue`)

## Verification Checklist
- [ ] `python -m compileall -q main.py config.py db modules workers web` passes
- [ ] `h264_nvenc` GPU encoding verified (no regressions)
- [ ] No videos, audio, `.env`, `.venv/`, DBs, or `storage/` files staged
- [ ] UI verified cleanly with zero horizontal overflow
