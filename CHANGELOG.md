# Changelog

All notable changes to **Clip Factory Studio** are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/).

---

## [2.0.0] — Clip Factory Studio

### Added
- **Neutral Dark Studio UI Redesign (Linear / OpusClip aesthetic):**
  - True neutral dark palette (`#09090B` canvas, `#111113` cards, `#18181B` hover, `#27272A` borders, `#6366F1` accent) with `Inter` + `JetBrains Mono` typography.
  - Slim left sidebar (`Quick Clip`, `Campaigns`, `Review Queue` with live pending badge, `Channels`, `Workers & Logs`) + slim top status bar (`Gemini`, `Render`, `Upload`).
  - Decluttered Review Queue cards with single compact metadata line, sticky **Peak Upload Clock**, and unified **Edit Details & Re-render** disclosure.
  - Clean read-only **Channels** summary cards with quota progress bars, IP/VPN pills, collapsible `+ Add New Channel` drawer, and centered **Edit Channel** modal.
  - Focused **Quick Clip** hero card with collapsible **Advanced Options**.
- **Phase 2 Pro-Quality Video & Audio Engine:**
  - Fast HSV histogram + luminance **scene-cut detector** with immediate frame-1 EMA camera reset.
  - **MediaPipe Face Mesh (`FaceLandmarker`) lip-sync** paired with Whisper speech intervals to lock onto the active speaker in multi-face shots, plus balanced 2-speaker top/bottom split-screen.
  - **Smart Wide-Frame Fallback** (`16:9` fit-to-width over softly blurred or black vertical backdrop) for charts, slides, screen-shares, and non-face segments (`> 1.5s`).
  - **AI Subtitle Proofreader** (sparse-index Gemini spell-check using video title context with 100% timestamp alignment).
  - **Multi-Segment Stitching** (`sub_segments`) with 150ms visual cross-dissolve, 150ms audio `acrossfade`, and soft swoosh SFX.
  - **Stat Callout Badges** (`$10M`, `99%`, `3 Steps`) rendered above the subtitle safe zone in `viral` mode & `value` preset.
  - **2-Stage Clean Pre-Burn Cache & Instant Fast GPU Re-Burn (~1.5–2s):** Edit caption words, edit/hide `hook_banner_text`, and nudge start/end trim (`-0.5s / +0.5s`) directly from Review Queue without re-running Whisper or face tracking.
- **Pipeline Reliability & Storage Hygiene:**
  - Cross-source **YouTube Media ID Duplicate Guard** (`source_videos.media_id`) preventing re-clipping overlapping timestamp ranges.
  - **Live 4-Stage Progress Stepper** (`Download %`, `Transcribe %`, `Face Track %`, `Render %`) on `/queue` and `/api/health`.
  - **Auto & Manual Disk Cleanup** (`AUTO_CLEAN_SOURCE_AFTER_DAYS=3`, `Clean Raw Downloads` button showing exact MB freed while preserving transcripts, brand logos, and rendered Shorts).

---

## [1.5.0] — Quick Clip / Growth Mode (3-Axis Auto AI Engine)

### Added
- **Channel-Agnostic Quick Clip (`/manual`):** Batch paste YouTube URLs or local video paths with 3 independent selectors (`Preset × Mood × Editing Mode`), all defaulting to `Auto`.
- **Gemini Auto-Analyze Engine:** Analyzes video title + full transcript before cutting clips, resolving Preset/Mood/Mode (including per-clip dynamic Mood & Mode) and logging reasoning.
- **4 Generic Content Presets** (`podcast`, `value`, `hype`, `curiosity`), **5 Moods** (`dark`, `hype`, `clean`, `curious`, `raw` with dedicated `assets/music/<mood>/` folders), and **4 Editing Modes** (`viral`, `clean_pro`, `story`, `raw`).
- **Dead-Air Jump-Cut Pacing** with drift-free `15ms` triangular audio crossfades and exact timestamp remapping.
- **Broadcast Audio Mastering:** 80 Hz highpass + vocal presence EQ + compression + FFmpeg `loudnorm` (`I=-14:TP=-1.5:LRA=11`).
- **1-Click GPU Re-render** on Review Queue cards to switch Preset/Mood/Mode anytime.

---

## [1.0.0] — Content Rewards Pipeline & Isolated Multi-Channel Uploader

### Added
- 1-URL Content Rewards Campaign Analyzer with Google Docs/Notion brief parsing, multimodal reference image analysis, Account Profile **CAN / CHECK / CANNOT** eligibility matrix, and automatic logo green-screen/solid-BG removal.
- CUDA `faster-whisper` word-level transcription, OpenCV YuNet face tracking, animated `.ass` subtitles, contextual B-roll/popups, and `h264_nvenc` GPU rendering.
- Isolated Playwright multi-channel uploader for YouTube Shorts (Shadow DOM aware) and TikTok Studio (with mandatory Urban VPN US handoff & US browser identity).
- Live Top-Tier Audience **Peak Upload Clock** (US ET, US PT, UK, Australia) and Manual CR Submit Assist bar.
