from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API & AI
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    pexels_api_key: str = ""  # Optional free Pexels API key for moving stock video B-roll

    # Server
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    # Transcription
    whisper_device: str = "auto"  # auto | cuda | cpu
    whisper_model: str = "base.en"
    whisper_compute_type: str = "int8"

    # Video rendering
    video_encoder: str = "auto"  # auto | h264_nvenc | libx264
    output_width: int = 1080
    output_height: int = 1920
    output_fps: int = 30
    enable_jump_cuts: bool = True  # Dead-air jump-cut tightening (>0.40s pauses trimmed to 0.08s buffer)
    enable_depth_layer: bool = True  # Cinema "Text Behind Speaker" depth compositing on key beats
    depth_model: str = "mediapipe"  # mediapipe | rvm_onnx
    enable_floating_emojis: bool = False  # Keep False by default so floating icons never hit faces/captions
    censor_heavy_profanity: bool = True  # Auto-mute heavy profanity (250ms dip) + mask in .ass captions
    growth_speed_factor: float = 1.0  # Optional subtle speed boost (e.g. 1.02) in Channel Growth Mode
    music_duck_threshold_db: float = -22.0
    music_volume_db: float = -24.0
    sfx_volume_db: float = -15.5

    # Playwright & Content Rewards
    playwright_headless: bool = False
    content_rewards_url: str = "https://contentrewards.com/c/discover"

    # US Browser Identity (Timezone, Locale, Geolocation, WebRTC leak protection)
    browser_timezone_id: str = "America/New_York"
    browser_locale: str = "en-US"
    browser_geo_latitude: float = 40.7128
    browser_geo_longitude: float = -74.0060
    tiktok_default_location: str = "New York, United States"

    # Campaign hunter filter thresholds
    min_rpm_usd: float = 1.0
    min_budget_remaining_usd: float = 500.0
    min_budget_remaining_pct: float = 15.0

    # Upload pacing & safety
    upload_delay_min_minutes: int = 15
    upload_delay_max_minutes: int = 30
    max_shorts_per_channel_per_day: int = 2
    cr_submit_deadline_minutes: int = 30
    auto_submit_to_cr: bool = False  # False = Manual submit assist (safer, avoids submitting wrong URLs)

    # Automatic disk cleanup & low-disk safety guard (keeps transcripts & active clips intact)
    min_free_disk_gb: float = 5.0
    auto_clean_raw_sources: bool = True
    auto_clean_rejected_days: int = 1
    auto_clean_uploaded_days: int = 7
    auto_clean_source_after_days: int = 3
    auto_clean_source_when_rendered: bool = True

    # Paths
    @property
    def db_path(self) -> Path:
        return BASE_DIR / "storage" / "clip_factory.db"

    @property
    def storage_dir(self) -> Path:
        return BASE_DIR / "storage"

    @property
    def profiles_dir(self) -> Path:
        return self.storage_dir / "profiles"

    @property
    def cr_session_dir(self) -> Path:
        return self.profiles_dir / "cr_session"

    @property
    def raw_videos_dir(self) -> Path:
        return self.storage_dir / "raw_videos"

    @property
    def rendered_clips_dir(self) -> Path:
        return self.storage_dir / "rendered_clips"

    @property
    def transcripts_dir(self) -> Path:
        return self.storage_dir / "transcripts"

    @property
    def subtitles_dir(self) -> Path:
        return self.storage_dir / "subtitles"

    @property
    def assets_dir(self) -> Path:
        return BASE_DIR / "assets"

    @property
    def fonts_dir(self) -> Path:
        return self.assets_dir / "fonts"

    @property
    def sfx_dir(self) -> Path:
        return self.assets_dir / "sfx"

    @property
    def music_dir(self) -> Path:
        return self.assets_dir / "music"

    def ensure_directories(self) -> None:
        for directory in (
            self.storage_dir,
            self.profiles_dir,
            self.cr_session_dir,
            self.raw_videos_dir,
            self.rendered_clips_dir,
            self.transcripts_dir,
            self.subtitles_dir,
            self.fonts_dir,
            self.sfx_dir,
            self.music_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()


@lru_cache(maxsize=1)
def detect_video_encoder() -> str:
    """Return 'h264_nvenc' if available and requested, else 'libx264' (cached for instant API responses)."""
    pref = settings.video_encoder.strip().lower()
    if pref in ("h264_nvenc", "libx264"):
        return pref
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return "libx264"
    sub_kwargs: dict = {
        "capture_output": True,
        "text": True,
        "check": False,
    }
    if os.name == "nt":
        sub_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            timeout=5,
            **sub_kwargs,
        )
        if "h264_nvenc" in out.stdout:
            # Verify NVENC actually initializes on this GPU
            probe = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=256x256:d=0.1",
                    "-c:v",
                    "h264_nvenc",
                    "-f",
                    "null",
                    "-",
                ],
                timeout=8,
                **sub_kwargs,
            )
            if probe.returncode == 0:
                return "h264_nvenc"
    except Exception:
        pass
    return "libx264"
