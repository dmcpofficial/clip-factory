# Clip Factory (V1 — 5-Channel MVP)

Local-first Python web application for automating Content Rewards clipping campaigns into 9:16 YouTube Shorts.

## Quick Start

1. **Add your Gemini API key** to `clip_factory/.env`:
   ```env
   GEMINI_API_KEY=your_key_here
   ```
2. **Start the local web server & background workers**:
   ```powershell
   cd "c:\Users\dmcpc\Desktop\Clipping Project\clip_factory"
   .\.venv\Scripts\python.exe main.py
   ```
3. **Open the dashboard**: `http://127.0.0.1:8000`
4. **Sign in once**:
   - Go to **Channels** -> click **Open Login Browser** on `ch_01`..`ch_05` to sign into each YouTube Studio profile (isolated `user_data_dir`, optional per-channel proxy).
   - Go to **Campaigns** -> click **Open CR Login Browser** to sign into Content Rewards once.
5. **Run the pipeline**:
   - Click **Run Campaign Hunter** or add a campaign + Google Doc rules URL + source YouTube/Drive video URLs.
   - The **Render Worker** downloads, transcribes (`faster-whisper`), plans viral clips (Gemini), tracks active speakers (`PySceneDetect` + `MediaPipe`), builds animated `.ass` captions, and renders 1080x1920 Shorts (`h264_nvenc` / `libx264`).
   - Review clips in **Review Queue** -> click **Approve & Queue Upload**.
   - The **Upload Worker** uploads 1 Short at a time with randomized 15–30 minute delays, immediately submits the link to Content Rewards within the 30-minute rule, and auto-cleans raw source videos.
