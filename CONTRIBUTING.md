# Contributing to Clip Factory Studio

Thanks for your interest in improving **Clip Factory Studio**!

## Development Setup

1. Clone the repository and create a local Python 3.11+ virtual environment inside `clip_factory/`:
   ```powershell
   cd clip_factory
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   playwright install chromium
   ```
2. Copy `.env.example` to `.env` and add your local `GEMINI_API_KEY`.
3. Launch the local Studio server:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

## Engineering Guidelines

- **Keep GPU Encoding & Existing Workflows Intact:** Never break `h264_nvenc` encoding, Content Rewards campaign rules enforcement, Quick Clip 3-axis Auto mode, or the Urban VPN US gate for TikTok profiles.
- **Safe Additive DB Migrations:** Any new column in `db/database.py` must be applied via safe `PRAGMA table_info(...)` additive `ALTER TABLE` checks so existing SQLite databases upgrade seamlessly without data loss.
- **Never Commit Secrets or Media:** Double-check `git status` before pushing — `.env`, `.venv/`, `storage/`, `*.mp4`, `*.wav`, `*.db`, and browser profiles must remain excluded by `.gitignore`.
- **Verify Before Opening a PR:**
  ```powershell
  .\.venv\Scripts\python.exe -m compileall -q main.py config.py db modules workers web
  ```

## Pull Requests

1. Fork or branch off `main` with a descriptive branch name (e.g. `feat/broll-transitions` or `fix/ass-margin`).
2. Keep changes focused and modular.
3. Fill out the Pull Request template with a short summary and verification notes.
