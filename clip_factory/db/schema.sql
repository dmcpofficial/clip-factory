PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS channels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slot_code TEXT NOT NULL UNIQUE,          -- e.g. ch_01 .. ch_30
    platform TEXT NOT NULL DEFAULT 'youtube', -- youtube | tiktok | both
    name TEXT NOT NULL,
    niche TEXT DEFAULT '',
    profile_dir TEXT NOT NULL,
    proxy_url TEXT DEFAULT '',
    daily_limit INTEGER NOT NULL DEFAULT 2,
    is_active INTEGER NOT NULL DEFAULT 1,
    notes TEXT DEFAULT '',
    last_upload_at TEXT DEFAULT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS campaigns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT UNIQUE,
    name TEXT NOT NULL,
    creator_name TEXT DEFAULT '',
    platform_url TEXT DEFAULT '',
    rules_doc_url TEXT DEFAULT '',
    source_media_urls_json TEXT NOT NULL DEFAULT '[]',
    rpm_usd REAL NOT NULL DEFAULT 0.0,
    total_budget_usd REAL NOT NULL DEFAULT 0.0,
    remaining_budget_usd REAL NOT NULL DEFAULT 0.0,
    remaining_budget_pct REAL NOT NULL DEFAULT 0.0,
    platforms_json TEXT NOT NULL DEFAULT '["youtube_shorts"]',
    allowed_platforms TEXT NOT NULL DEFAULT '[]',
    platform_payouts_json TEXT NOT NULL DEFAULT '{}',
    rules_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'discovered',  -- discovered | approved | paused | exhausted | rejected
    last_checked_at TEXT DEFAULT (datetime('now')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS source_videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL,
    source_url TEXT NOT NULL,
    title TEXT DEFAULT '',
    local_path TEXT DEFAULT '',
    duration_sec REAL DEFAULT 0.0,
    transcript_path TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | downloading | downloaded | transcribing | transcribed | planned | cleaned | failed
    error_message TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (campaign_id) REFERENCES campaigns(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL,
    source_video_id INTEGER NOT NULL,
    channel_id INTEGER DEFAULT NULL,
    target_platform TEXT NOT NULL DEFAULT '', -- youtube | tiktok (empty = infer from channel)
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    hook_text TEXT DEFAULT '',
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    duration_sec REAL NOT NULL,
    viral_score REAL NOT NULL DEFAULT 0.0,
    plan_json TEXT NOT NULL DEFAULT '{}',
    subtitle_path TEXT DEFAULT '',
    rendered_path TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'planned',  -- planned | rendering | ready_for_review | approved | rejected | uploading | uploaded | submitted | failed
    youtube_url TEXT DEFAULT '',
    uploaded_at TEXT DEFAULT NULL,
    submitted_at TEXT DEFAULT NULL,
    submission_status TEXT DEFAULT '',
    error_message TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (campaign_id) REFERENCES campaigns(id) ON DELETE CASCADE,
    FOREIGN KEY (source_video_id) REFERENCES source_videos(id) ON DELETE CASCADE,
    FOREIGN KEY (channel_id) REFERENCES channels(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_name TEXT NOT NULL,
    job_type TEXT NOT NULL,
    ref_id INTEGER DEFAULT NULL,
    level TEXT NOT NULL DEFAULT 'INFO',
    message TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(status);
CREATE INDEX IF NOT EXISTS idx_clips_channel_uploaded ON clips(channel_id, uploaded_at);
CREATE INDEX IF NOT EXISTS idx_source_videos_status ON source_videos(status);
CREATE INDEX IF NOT EXISTS idx_campaigns_status ON campaigns(status);
CREATE INDEX IF NOT EXISTS idx_job_logs_created ON job_logs(created_at DESC);
