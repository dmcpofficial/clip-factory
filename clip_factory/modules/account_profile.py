from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import settings


DEFAULT_ACCOUNT_PROFILE: dict[str, Any] = {
    "max_followers": 99,
    "account_age_days": 7,
    "existing_posts": 3,
    "allow_dedicated_fan_page": False,
    "allow_analytics_recording": True,
}


def _profile_path() -> Path:
    settings.ensure_directories()
    return settings.storage_dir / "account_profile.json"


def load_account_profile() -> dict[str, Any]:
    """Load the user's current account capabilities for dynamic CAN/CANNOT campaign filtering."""
    p = _profile_path()
    data = dict(DEFAULT_ACCOUNT_PROFILE)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data.update({
                    "max_followers": max(0, int(raw.get("max_followers", data["max_followers"]))),
                    "account_age_days": max(0, int(raw.get("account_age_days", data["account_age_days"]))),
                    "existing_posts": max(0, int(raw.get("existing_posts", data["existing_posts"]))),
                    "allow_dedicated_fan_page": bool(raw.get("allow_dedicated_fan_page", data["allow_dedicated_fan_page"])),
                    "allow_analytics_recording": bool(raw.get("allow_analytics_recording", data["allow_analytics_recording"])),
                })
        except Exception:
            pass
    return data


def save_account_profile(profile: dict[str, Any]) -> dict[str, Any]:
    clean = {
        "max_followers": max(0, int(profile.get("max_followers", 99))),
        "account_age_days": max(0, int(profile.get("account_age_days", 7))),
        "existing_posts": max(0, int(profile.get("existing_posts", 3))),
        "allow_dedicated_fan_page": bool(profile.get("allow_dedicated_fan_page", False)),
        "allow_analytics_recording": bool(profile.get("allow_analytics_recording", True)),
    }
    _profile_path().write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return clean
