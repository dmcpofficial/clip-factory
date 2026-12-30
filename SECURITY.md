# Security & Privacy Policy

## Local-First Architecture

Clip Factory Studio is designed to run **100% locally** on your machine:

- **API Keys:** Stored exclusively in your local `clip_factory/.env` file (ignored by Git via `.gitignore`). Never commit `.env` or hardcode API keys in source files.
- **Browser Sessions:** Isolated Playwright Chromium profiles live strictly in `clip_factory/storage/profiles/` (ignored by Git). No credentials or cookies are ever uploaded or shared.
- **Media & Database:** Raw videos, rendered Shorts, transcripts, subtitles, and `clip_factory.db` remain in `clip_factory/storage/` (ignored by Git).
- **Safe Disk Cleanup:** `modules/storage_cleaner.py` strictly scopes deletions to files inside `clip_factory/storage/raw_videos/` and stale `clip_*_clean.mp4` caches. It never touches external user folders, `brand_camp_*` brand logos, active jobs, transcripts, or final rendered clips.

## Reporting a Vulnerability

If you discover a security issue (such as accidental secret exposure, path traversal in media endpoints, or unsafe subprocess input handling), please open a private report or issue with steps to reproduce and avoid posting live credentials or tokens.
