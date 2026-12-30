<div align="center">

<img src="docs/images/banner.svg" alt="Clip Factory Studio Banner" width="100%" />

<br/><br/>

[![CI](https://github.com/dmcpofficial/clip-factory/actions/workflows/ci.yml/badge.svg)](https://github.com/dmcpofficial/clip-factory/actions/workflows/ci.yml)
![Release](https://img.shields.io/badge/Release-v2.0.0_Studio-6366F1?style=flat-square)
[![Author](https://img.shields.io/badge/Created_by-Pasindu_Dissanayaka_(@dmcpofficial)-18181B?style=flat-square&logo=github&logoColor=white)](https://github.com/dmcpofficial)
![License](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Studio_UI-009688?style=flat-square&logo=fastapi&logoColor=white)
![FFmpeg NVENC](https://img.shields.io/badge/GPU-h264__nvenc-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Gemini AI](https://img.shields.io/badge/AI-Google_Gemini-4285F4?style=flat-square&logo=googlegemini&logoColor=white)
![Platform](https://img.shields.io/badge/Platforms-YouTube_Shorts_%7C_TikTok-FF0000?style=flat-square)

<p>
  <strong>Local-first AI short-form video studio</strong> turning long-form YouTube videos, podcasts, Google Drive / Dropbox footage, and Content Rewards campaigns into high-retention <strong>9:16 YouTube Shorts &amp; TikToks</strong> — powered by CUDA <code>faster-whisper</code>, Google Gemini, OpenCV YuNet + MediaPipe Face Mesh, FFmpeg <code>h264_nvenc</code>, and isolated Playwright profiles.
</p>

<p>
  <a href="#studio-interface">Screenshots</a> &bull;
  <a href="#key-features">Features</a> &bull;
  <a href="#quick-start-installation">Quick Start</a> &bull;
  <a href="#complete-step-by-step-usage-guide">Usage Guide</a> &bull;
  <a href="CHANGELOG.md">Changelog</a> &bull;
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

</div>

---

## Studio Interface

<table>
  <tr>
    <td width="50%">
      <img src="docs/images/quick_clip.png" alt="Quick Clip / Growth Mode" />
      <p align="center"><sub><strong>Quick Clip (<code>/manual</code>)</strong> — 3-Axis Auto Preset/Mood/Mode + collapsible Advanced Options</sub></p>
    </td>
    <td width="50%">
      <img src="docs/images/review_queue.png" alt="Review Queue & Sticky Peak Upload Clock" />
      <p align="center"><sub><strong>Review Queue (<code>/review</code>)</strong> — Decluttered 9:16 cards, ~2s Fast GPU Re-burn &amp; live Peak Upload Clock</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/images/channels.png" alt="Isolated Multi-Channel Summary Cards" />
      <p align="center"><sub><strong>Channels (<code>/channels</code>)</strong> — Isolated YouTube &amp; TikTok profiles, US VPN status, quota bars &amp; Edit modal</sub></p>
    </td>
    <td width="50%">
      <img src="docs/images/workers_logs.png" alt="Workers, Live 4-Stage Progress & Storage Cleanup" />
      <p align="center"><sub><strong>Workers &amp; Logs (<code>/queue</code>)</strong> — Live 4-stage progress (Download/Transcribe/Face Track/Render) &amp; 1-click Disk Cleanup</sub></p>
    </td>
  </tr>
</table>

---

## Table of Contents

1. [What Clip Factory Does](#what-clip-factory-does)
2. [System Architecture](#system-architecture)
3. [Key Features](#key-features)
   - [Quick Clip / Growth Mode (3-Axis Auto AI Engine)](#1-quick-clip--growth-mode-3-axis-auto-ai-engine)
   - [Pro-Quality Video & Audio Engine](#2-pro-quality-video--audio-engine)
   - [Review Queue Power Controls & Fast GPU Re-Burn](#3-review-queue-power-controls--fast-gpu-re-burn)
   - [Content Rewards Campaign Analyzer & Dual Audit](#4-content-rewards-campaign-analyzer--dual-audit)
   - [Isolated Multi-Channel YouTube & TikTok Uploader](#5-isolated-multi-channel-youtube--tiktok-uploader)
   - [Workers, Live 4-Stage Progress & Auto Disk Cleanup](#6-workers-live-4-stage-progress--auto-disk-cleanup)
4. [Hardware & Software Requirements](#hardware--software-requirements)
5. [Quick Start Installation](#quick-start-installation)
6. [Configuration (`.env`)](#configuration-env)
7. [Complete Step-by-Step Usage Guide](#complete-step-by-step-usage-guide)
8. [Custom Assets (Music, SFX, Fonts)](#custom-assets-music-sfx-fonts)
9. [Project Structure](#project-structure)
10. [Troubleshooting & Best Practices](#troubleshooting--best-practices)

---

## What Clip Factory Does

Clip Factory runs **100% locally on your Windows PC** with a modern Linear/OpusClip-inspired neutral dark Studio UI (`http://127.0.0.1:8000`). It supports two complete workflows side by side:

| Workflow | Best For | How It Works |
| :--- | :--- | :--- |
| **Quick Clip / Growth Mode (`/manual`)** | Growing your own YouTube Shorts & TikTok channels fast | Paste 1+ YouTube links or local video paths → leave **Preset / Mood / Editing Mode** on **Auto** → Gemini analyzes the transcript, picks optimal settings per clip, proofreads captions, and renders GPU Shorts. |
| **Content Rewards Mode (`/campaigns`)** | Paid clipping campaigns on Content Rewards | Paste a campaign URL → scrapes payout, budget, Google Docs/Notion briefs, reference images & logos → runs **CAN / CHECK / CANNOT** eligibility audit → clips strictly to brief rules → assists manual submission within the 30m window. |

---

## System Architecture

```mermaid
flowchart LR
    A["YouTube / Drive / Dropbox / Local Video"] --> B["Downloader & Media ID Cache"]
    B --> C["faster-whisper CUDA<br/>(Word-Level Timestamps)"]
    C --> D["Gemini AI Engine<br/>Auto-Analyze + Story Arc Planner<br/>+ Subtitle Proofreader"]
    D --> E["Active Speaker Tracker<br/>Histogram Scene Cuts + YuNet<br/>+ MediaPipe Lip-Sync + Wide-Frame"]
    E --> F["2-Stage GPU Renderer (h264_nvenc)<br/>Stage A: Clean Master + Loudnorm Audio<br/>Stage B: Hook Banner + Safe-Zone .ass"]
    F --> G["Review Queue Studio<br/>Fast ~2s Re-burn + Trim Nudges<br/>+ Sticky Peak Upload Clock"]
    G --> H["Isolated Playwright Profiles<br/>YouTube Studio & TikTok Studio (US VPN)"]
```

---

## Key Features

### 1. Quick Clip / Growth Mode (3-Axis Auto AI Engine)

Channel-agnostic direct clipping with **3 independent selectors — all defaulting to `Auto`**:

- **Auto-Analyze Engine:** Before cutting clips, Gemini reads the video title and full transcript to automatically detect the best **Preset**, **Mood**, and **Editing Mode** (even adapting Mood & Mode *per clip* — e.g., an emotional confession gets `story + dark` while a fast rant gets `viral + hype`).
- **Strict Quality Bar:** Every clip (25–55s sweet spot) must follow a complete mini-story arc (`0–3s Instant Hook → Tension/Value → Clean Payoff/Looping End`). Clips scoring below **7.0 / 10** are automatically skipped.

#### Content Presets (Visual & Hook Identity)
| Preset | Accent | Hook Focus | Special Behavior |
| :--- | :---: | :--- | :--- |
| `podcast` | `#FFE600` Yellow | Storytelling, debates, candid confessions | Prioritizes 2-speaker top/bottom split-screen |
| `value` | `#00E676` Green | Actionable tips, money, frameworks | Auto-emphasizes numbers / `$` / `%` + Stat Callouts |
| `hype` | `#FF5500` Orange | Grit, discipline, work ethic, comebacks | Skips directionless screaming/noise; punchier emphasis |
| `curiosity` | `#00F0FF` Cyan | Facts, science, psychology, "did you know" | Prioritizes contextual B-roll overlays |

#### Mood Engine (Color Grade, Music Folder & SFX)
| Mood | Color Grade | Music Bed (`assets/music/<mood>/`) | SFX Level |
| :--- | :--- | :--- | :--- |
| `dark` | Moody contrast + subtle vignette | Cinematic bed (`-23 dB` ducked) | Moderate |
| `hype` | Punchy contrast & saturation + vignette | Energetic bed (`-22 dB` ducked) | Crisp whoosh/pop |
| `clean` | Balanced natural grade | Soft ambient / lo-fi (`-25 dB` ducked) | Minimal |
| `curious` | Crisp cool-neutral color balance | Ambient / synth (`-24 dB` ducked) | Light |
| `raw` | Natural color | **None** (voice-only mastering) | None |

#### Editing Mode Engine (Pacing & Overlays)
| Mode | Dead-Air Jump-Cuts | Hook Banner | Zooms | B-Roll & Stat Badges |
| :--- | :--- | :---: | :--- | :--- |
| `viral` | Trim pauses `> 0.35s` (`15ms` crossfades) | 3.5s Top Badge | `1.0x → 1.12x` on beats | Pexels B-roll + Stat Callouts |
| `clean_pro` | Trim long pauses `> 0.60s` | Off | Subtle `1.0x → 1.06x` | Skipped (broadcast polish) |
| `story` | Disabled (preserves dramatic pauses) | Off | Slow climax push-ins | Contextual B-roll |
| `raw` | Disabled | Off | None | None (framing + subs + audio only) |

---

### 2. Pro-Quality Video & Audio Engine

- **Fast Histogram Scene-Cut Reset:** Scans HSV histograms + luminance deltas to detect hard camera cuts to the exact frame and **immediately resets EMA smoothing** so the 9:16 crop snaps cleanly to the new speaker on frame 1 (zero sliding across cuts).
- **MediaPipe Face Mesh Active-Speaker Lip-Sync:** When 2+ faces appear in frame, measures inner-lip mouth-openness variance paired with Whisper speech timestamps to lock onto the speaking person — or automatically switches to a clean **top/bottom 9:16 split-screen** on balanced 2-speaker wide shots (`> 1.5s`).
- **Smart Wide-Frame Fallback:** When a shot (`> 1.5s`) has no prominent speaking face (charts, slides, screen-shares, wide action), renders a crisp **16:9 fit-to-width frame** over a darkened, softly blurred vertical background (or plain black bars if campaign rules forbid blur).
- **AI Subtitle Proofreader:** Sparse-index Gemini spell-check using the video title as context fixes proper nouns, creator names, and finance/tech terms with **100% exact timestamp alignment**.
- **Multi-Segment Stitching:** Gemini can optionally skip a boring 8–15s middle tangent and stitch 2 tight sub-segments seamlessly with a **150ms visual cross-dissolve**, **150ms audio crossfade**, and soft swoosh SFX.
- **Stat Callouts:** Crisp dark-glass badges (e.g. `$10M`, `99%`, `3 Steps`) rendered for 2s above the subtitle safe zone in `viral` and `value` modes.
- **Platform Safe-Zone Subtitles (`.ass`):** 2–3 words per chunk, centered at ~70% height with generous side margins (`MarginL=100, MarginR=175`) clear of YouTube Shorts & TikTok right-side buttons and bottom captions.
- **Broadcast Audio Mastering:** 80 Hz high-pass filter → vocal presence EQ → light compression → FFmpeg `loudnorm` (`I=-14:TP=-1.5:LRA=11`) → drift-free `15ms` triangular jump-cut crossfades → sidechain-ducked background music.

---

### 3. Review Queue Power Controls & Fast GPU Re-Burn

- **Decluttered Studio Cards:** 9:16 video player on the left; Score badge, compact single-line metadata summary, Title/Hook, Description, Target Channel, primary green `Approve & Queue Upload` CTA, and compact `Save / Download / Reject` actions on the right.
- **Instant GPU Fast Re-Burn (~1.5–2s):** Every clip saves a pre-burn clean master (`clip_{id}_clean.mp4`) until approved or cleaned. Expand **Edit Details & Re-render** on any card to:
  - Fix any misspelled caption word while keeping exact timestamps
  - Edit or hide the `Top Hook Banner` text
  - Nudge **Start / End** trim by **`-0.5s / +0.5s`**
  - Re-burn directly onto the clean master via `h264_nvenc` in ~2 seconds **without re-running Whisper or face tracking**
  - Or switch **Preset / Mood / Mode** and queue a full GPU re-render.
- **Sticky Peak Upload Clock:** Live clocks and reverse countdowns for top-tier English audiences (**US & Canada ET**, **US West PT**, **UK London**, **Australia Sydney**) showing `LIVE PEAK`, `PRE-PEAK`, and your exact local time windows.

---

### 4. Content Rewards Campaign Analyzer & Dual Audit

- **1-URL Campaign Analyzer:** Opens the campaign using your saved Playwright session, extracts RPM, remaining budget, allowed platforms (YouTube Shorts & TikTok), Google Docs/Notion briefs, reference screenshots, and brand logo links.
- **Account Eligibility Red-Flag Filter:** Configure **My Account Profile** (max followers, account age, prior posts, dedicated fan pages) to get a rule-by-rule **CAN / CHECK / CANNOT + WHY** audit before clipping.
- **Strict Rules Compliance:** Automatically enforces required/forbidden `@mentions` (platform-aware for YouTube vs TikTok), required/forbidden `#hashtags`, top-tier audience geo tags (`#US #Canada`), green-screen/solid-background logo removal, and corner watermark placement.
- **Safe Manual Submit Assist:** Copies live post URL, opens the campaign submit page, and displays a live 30-minute submission countdown timer (`AUTO_SUBMIT_TO_CR=False` by default so wrong URLs are never auto-submitted).

---

### 5. Isolated Multi-Channel YouTube & TikTok Uploader

- **Clean Summary Cards & Edit Modal (`/channels`):** Every account runs in its own isolated Playwright persistent browser profile (`storage/profiles/<slot_code>`) — **no YouTube Data API required**.
- **US Browser Identity:** Automatic `America/New_York` timezone, `en-US` locale, NYC geolocation, and WebRTC leak protection on every profile, plus per-channel US Proxy support and 1-click **Check IP**.
- **Dual-Platform Support (`YouTube`, `TikTok`, or `Both`):** Choose to upload to `YT Only`, `TT Only`, or `Both` per clip.
- **Mandatory Urban VPN US Gate for TikTok:** Before loading `tiktok.com` on any TikTok or dual-platform channel, Clip Factory opens a local handoff screen (`/tiktok-launch`) alongside the Urban VPN extension tab and waits for US VPN activation before redirecting to TikTok Studio Upload.
- **Anti-Spam Upload Pacing:** Single-concurrency upload worker with automatic 15–30 minute randomized spacing and per-channel daily caps.

---

### 6. Workers, Live 4-Stage Progress & Auto Disk Cleanup

- **Live 4-Stage Progress (`/queue`):** Real-time percentage bars for `Download %`, `Transcribe %`, `Face Track %`, and `Render %`, plus Pause / Resume / Wake controls.
- **Cross-Source Duplicate Guard:** Tracks canonical `media_id` (e.g. `yt_<video_id>`) in SQLite so overlapping timestamp ranges from the same YouTube video are never re-clipped.
- **Automatic & Manual Disk Cleanup:** Automatically cleans completed raw downloads older than `AUTO_CLEAN_SOURCE_AFTER_DAYS` (default `3` days) and stale pre-burn caches, plus a 1-click **Clean Raw Downloads** button on `/queue` showing exact MB freed — while **always preserving transcripts, brand logos, active jobs, and rendered Shorts**.

---

## Hardware & Software Requirements

| Component | Recommended | Minimum |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 (64-bit) |
| **Python** | Python 3.11+ | Python 3.10+ |
| **GPU** | NVIDIA GTX 1060 6GB+ (CUDA + `h264_nvenc`) | CPU fallback (`libx264` + Whisper CPU) |
| **FFmpeg** | FFmpeg 6+ with NVENC & libass in `PATH` | FFmpeg in `PATH` |
| **Browser** | Google Chrome (installed on host) + Playwright Chromium | Playwright Chromium |
| **API Keys** | `GEMINI_API_KEY` (required), `PEXELS_API_KEY` (optional) | `GEMINI_API_KEY` |

---

## Quick Start Installation

### 1. Clone the Repository
```powershell
git clone https://github.com/dmcpofficial/clip-factory.git
cd clip-factory\clip_factory
```

### 2. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium
```

### 3. Verify FFmpeg & NVENC GPU Support
```powershell
ffmpeg -version
ffmpeg -hide_banner -encoders | Select-String nvenc
```

### 4. Configure `.env`
```powershell
Copy-Item .env.example .env
notepad .env
```
Add your `GEMINI_API_KEY` (from Google AI Studio) and optional `PEXELS_API_KEY` (free key from Pexels for moving vertical video B-roll in `viral` mode).

### 5. Launch Clip Factory Studio
```powershell
.\.venv\Scripts\python.exe main.py
```
Open **`http://127.0.0.1:8000`** in your browser!

> **Tip (1-Click Desktop Shortcut):** You can create a Windows shortcut running `powershell -WindowStyle Hidden` or `cmd /c` to start `main.py` and open `http://127.0.0.1:8000` automatically on double-click.

---

## Configuration (`.env`)

All settings live in `clip_factory/.env` (see [`.env.example`](clip_factory/.env.example)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key for Auto-Analyze, clip planning, subtitle proofreading, and campaign auditing. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary Gemini model (automatically falls back across Flash models on rate limit). |
| `PEXELS_API_KEY` | *(optional)* | Enables 2.5s moving vertical stock B-roll videos in `viral` mode (gracefully falls back to Openverse/Wikimedia photos if blank). |
| `WHISPER_DEVICE` | `auto` | `auto` (uses CUDA if available), `cuda`, or `cpu`. |
| `WHISPER_MODEL` | `base.en` | Whisper model (`base.en`, `small.en`, `medium.en`). |
| `VIDEO_ENCODER` | `auto` | `auto` (probes `h264_nvenc` first, falls back to `libx264`), `h264_nvenc`, or `libx264`. |
| `ENABLE_JUMP_CUTS` | `true` | Global toggle for dead-air jump-cut tightening (`> 0.35s–0.60s` pauses). |
| `GROWTH_SPEED_FACTOR` | `1.0` | Optional subtle playback speed boost (e.g. `1.02`) in Quick Clip mode. |
| `UPLOAD_DELAY_MIN_MINUTES` | `15` | Minimum randomized spacing between uploads. |
| `UPLOAD_DELAY_MAX_MINUTES` | `30` | Maximum randomized spacing between uploads. |
| `MAX_SHORTS_PER_CHANNEL_PER_DAY` | `2` | Default daily cap per newly created channel. |
| `AUTO_SUBMIT_TO_CR` | `false` | `false` = Manual Submit Assist bar (recommended); `true` = automated Playwright submission. |
| `AUTO_CLEAN_SOURCE_AFTER_DAYS` | `3` | Automatically deletes completed raw downloads older than N days (transcripts & clips always kept). |
| `AUTO_CLEAN_SOURCE_WHEN_RENDERED` | `false` | Set `true` to clean raw source video immediately after all its planned clips finish rendering. |

---

## Complete Step-by-Step Usage Guide

### A. Quick Clip / Growth Mode (`/manual`)
1. Open **Quick Clip** in the left sidebar.
2. Paste one or more **YouTube URLs** or **local `.mp4` paths** (1 per line).
3. Leave **Preset**, **Mood**, and **Editing Mode** on **`Auto`** (or lock any combination manually).
4. *(Optional)* Expand **Advanced Options** to set clip count, length sweet spot, framing (`9:16 + Split`, `1:1 Black`, `16:9 Black`), speed (`1.00x` / `1.02x`), time window (`mm:ss`), or a custom focus prompt.
5. Click **`⚡ Quick Clip Now`**. Watch live `Download % → Transcribe % → Face Track % → Render %` progress in the top bar or **Workers & Logs**.

### B. Reviewing, Fast Re-Burning & Approving (`/review`)
1. Click **Review Queue** in the sidebar (shows live badge count of clips waiting).
2. Preview each rendered 9:16 Short. Check the **Peak Upload Clock** on the right to see if a top-tier US/UK/AU peak window is active or starting soon.
3. Want to fix a caption typo, change the top hook banner, or trim half a second?
   - Expand **`Edit Details & Re-render`**.
   - Edit any word inside `[start-end]` lines, update `Top Hook Banner`, or click **Start / End `-0.5` / `+0.5`** trim nudges.
   - Click **`⚡ Fast Re-burn Captions`** — updates the video in place in ~2 seconds on GPU!
   - Or pick a different **Preset / Mood / Mode** and click **`Re-render GPU`**.
4. Select your **Target Channel** (for dual `YT + TT` channels, choose `YT Only`, `TT Only`, or `Both`).
5. Click **`Approve & Queue Upload`** (moves the clip into the **Approved** tab and triggers the upload worker), or click **`☆ Save`** to store it in the **Saved** tab for later.

### C. Setting Up Isolated Channels & TikTok Urban VPN (`/channels`)
1. Go to **Channels** and click **`+ Add New Channel`** (choose `YouTube`, `TikTok`, or `Both (YT + TT)`).
2. Click **`▶ YT Login`** on a channel card to open its isolated Chrome profile and sign in to YouTube Studio once (session stays saved).
3. For **TikTok** or **Both** channels:
   - Click **`♫ TT Login`** → install **Urban VPN Proxy** from Chrome Web Store inside that profile once.
   - On every future TikTok launch or upload, Clip Factory automatically opens the Urban VPN tab beside the local `/tiktok-launch` handoff page. Switch Urban VPN to **United States** and close the VPN tab — TikTok Studio opens automatically!
4. Click **`Check IP`** (or **`Check All US IPs`**) to verify your outbound IP location, and click **`Edit`** on any card to update its name, niche, proxy URL, or daily cap.

### D. Running Content Rewards Campaigns (`/campaigns`)
1. Click **`Open CR Login Browser`** once to sign into `contentrewards.com`.
2. Configure **My Account Profile** (followers, account age, prior posts, dedicated fan pages) so the eligibility filter flags incompatible campaigns automatically.
3. Paste any Content Rewards campaign link into the **1-URL Smart Campaign Analyzer** and click **`Analyze Campaign`**.
4. Review the **Condition Grade**, **Editor Can Do**, **Red Flags**, and **Rule-by-Rule CAN / CHECK / CANNOT Matrix**.
5. Click **`Proceed & Start Clipping`** to save the campaign and queue all detected footage and brand logos automatically.
6. After approving & uploading a CR clip, use the **Manual CR Submit Ready** bar on `/review?view=uploaded` to copy the post URL, open the submit page, and click **`Mark Submitted ✓`**.

### E. Managing Workers & Freeing Disk Space (`/queue`)
- Monitor live 4-stage percentages (`Download %`, `Transcribe %`, `Face Track %`, `Render %`) and filter logs (`All`, `Errors`, `Warnings`, `Uploads`).
- Pause/Resume workers or click **`Trigger Next`** to skip the upload cooldown when you want an immediate upload.
- Click **`Clean Raw Downloads`** anytime to free gigabytes of completed raw videos & stale pre-burn caches safely (transcripts, brand logos, active jobs, and final rendered Shorts are never deleted).

---

## Custom Assets (Music, SFX, Fonts)

Drop your own royalty-free `.mp3` / `.wav` / `.m4a` tracks into mood-specific folders — Clip Factory automatically selects matching tracks and ducks them smoothly under speech:

```text
clip_factory/assets/
├── fonts/
│   └── Montserrat-ExtraBold.ttf      # Primary subtitle & hook banner font
├── models/
│   ├── face_detection_yunet_2023mar.onnx   # OpenCV YuNet face detector
│   └── face_landmarker.task                # MediaPipe Face Mesh lip-sync model
├── music/
│   ├── dark/       # Moody cinematic beds (-23 dB ducked)
│   ├── hype/       # Energetic motivational beds (-22 dB ducked)
│   ├── clean/      # Calm lo-fi / corporate beds (-25 dB ducked)
│   └── curious/    # Tech / ambient beds (-24 dB ducked)
└── sfx/            # 12 built-in sound effects (whoosh, swoosh_soft, pop, ding, boom, ...)
```

---

## Project Structure

```text
clip-factory/
├── README.md
├── .gitignore
└── clip_factory/
    ├── main.py                      # FastAPI + Uvicorn entrypoint & worker lifespan
    ├── config.py                    # Pydantic settings + NVENC GPU auto-detection
    ├── requirements.txt
    ├── .env.example
    ├── db/
    │   ├── schema.sql               # SQLite WAL schema
    │   └── database.py              # Async DB helpers + safe additive migrations
    ├── modules/
    │   ├── growth_presets.py        # 3-Axis Preset × Mood × Mode engine
    │   ├── ai_planner.py            # Auto-Analyze, Viral Arc Planner, Depth Beats, Subtitle Proofreader
    │   ├── depth_layer.py           # MediaPipe / RVM Depth Layering (Text Behind Speaker) + Geometry Guard
    │   ├── speaker_tracker.py       # Histogram Scene Cuts, YuNet, MediaPipe Lip-Sync, Wide-Frame
    │   ├── video_renderer.py        # 2-Stage GPU NVENC renderer, Stitching, Stat Badges, Fast Re-burn
    │   ├── subtitle_builder.py      # Safe-zone .ass builder + Review Queue subtitle parser
    │   ├── transcriber.py           # CUDA faster-whisper word-level transcription
    │   ├── downloader.py            # YouTube / Google Drive / Dropbox / Local + Brand Assets
    │   ├── broll_fetcher.py         # Pexels moving video + Openverse/Wikimedia photo fallback
    │   ├── doc_parser.py            # Multimodal brief/doc/image parser & CAN/CANNOT auditor
    │   ├── campaign_hunter.py       # Content Rewards scraper & session manager
    │   ├── sample_analyzer.py       # Reference clip style blueprint learner
    │   ├── storage_manager.py       # Local Storage Manager (/storage), Low-Disk Guard & Browser Cache Cleaner
    │   ├── system_monitor.py        # Zero-dependency background CPU, GPU (VRAM/temp) & RAM telemetry
    │   ├── yt_uploader.py           # Isolated Playwright YouTube Studio uploader (Shadow DOM aware)
    │   ├── tiktok_uploader.py       # Isolated Playwright TikTok Studio uploader + Urban VPN US gate
    │   └── cr_submitter.py          # Content Rewards submission helper
    ├── workers/
    │   ├── render_worker.py         # Single-concurrency download → transcribe → plan → render loop + low-disk guard
    │   └── upload_worker.py         # Single-concurrency spaced upload loop
    └── web/
        ├── routes.py                # FastAPI SSR & JSON API endpoints
        ├── static/                  # Canva Studio Logo & multi-size favicons
        └── templates/               # Neutral Dark Studio UI (base, manual, review, channels, campaigns, queue, storage)
```

---

## Troubleshooting & Best Practices

- **GPU Encoding Shows `libx264` Instead of `h264_nvenc`:** Ensure you have an NVIDIA GPU with up-to-date drivers and an FFmpeg build compiled with NVENC (`ffmpeg -encoders | Select-String nvenc`).
- **Large Raw Downloads Filling Disk:** Visit **Workers & Logs (`/queue`)** and click **Clean Raw Downloads** — or lower `AUTO_CLEAN_SOURCE_AFTER_DAYS=1` / set `AUTO_CLEAN_SOURCE_WHEN_RENDERED=true` in `.env`.
- **TikTok Proxy Auth Popup / Non-US Region:** Make sure the channel's `US Proxy URL` is empty if using Urban VPN, and verify Urban VPN is switched ON to **United States** before closing the VPN tab.
- **Never Commit Sensitive or Media Files:** `.gitignore` automatically blocks `.env`, `.venv/`, `storage/` (raw videos, rendered clips, transcripts, SQLite DBs, browser profiles), `*.mp4`, `*.wav`, and downloaded B-roll caches.

---

## About Me & Credits

> **Pasindu Dissanayaka** ([`@dmcpofficial`](https://github.com/dmcpofficial)) — Creator & Lead Developer of **Clip Factory Studio**.
>
> I build fast, local-first AI media pipelines, GPU-accelerated short-form video tools, and practical multi-channel creator automation systems designed to eliminate repetitive manual editing while keeping full control on your own hardware.

| Role | Creator | Profile |
|---|---|---|
| **Creator & Lead Developer** | **Pasindu Dissanayaka** | [![GitHub](https://img.shields.io/badge/GitHub-@dmcpofficial-18181B?style=flat-square&logo=github&logoColor=white)](https://github.com/dmcpofficial) |

### Powered By Open-Source & AI Technologies
- **Transcription:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CUDA)
- **AI Planning & Proofreading:** Google Gemini (`google-genai`)
- **Face Tracking & Active Speaker Lip-Sync:** OpenCV YuNet & Google MediaPipe Face Mesh
- **GPU Rendering & Mastering:** FFmpeg (`h264_nvenc`)
- **Studio UI & Automation:** FastAPI, Tailwind CSS, SQLite (WAL), and Playwright

---

## License

Released under the [MIT License](LICENSE) &copy; 2026 **Pasindu Dissanayaka (`@dmcpofficial`)**. See [SECURITY.md](SECURITY.md) for local-first privacy details and [CONTRIBUTING.md](CONTRIBUTING.md) to contribute.

<div align="center">
Designed &amp; built with care by <a href="https://github.com/dmcpofficial"><strong>Pasindu Dissanayaka (@dmcpofficial)</strong></a> &bull; Local-first short-form content automation.
</div>
