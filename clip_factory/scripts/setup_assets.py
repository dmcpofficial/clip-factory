"""Generate starter SFX WAVs, ambient music loop, and download Montserrat-ExtraBold.ttf."""
from __future__ import annotations

import math
import struct
import urllib.request
import wave
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SFX_DIR = BASE_DIR / "assets" / "sfx"
MUSIC_DIR = BASE_DIR / "assets" / "music"
FONTS_DIR = BASE_DIR / "assets" / "fonts"


def write_wav(path: Path, samples: list[float], sample_rate: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for s in samples:
            clamped = max(-1.0, min(1.0, s))
            frames.extend(struct.pack("<h", int(clamped * 32767)))
        wf.writeframes(bytes(frames))


def generate_sfx() -> None:
    sr = 44100

    # 1. pop.wav (short punchy pitch-drop sine)
    pop_samples = []
    for i in range(int(sr * 0.14)):
        t = i / sr
        env = math.exp(-t * 28.0)
        freq = 520.0 * math.exp(-t * 14.0) + 120.0
        pop_samples.append(0.75 * env * math.sin(2.0 * math.pi * freq * t))
    write_wav(SFX_DIR / "pop.wav", pop_samples, sr)

    # 2. boom.wav (sub-bass impact)
    boom_samples = []
    for i in range(int(sr * 0.65)):
        t = i / sr
        env = math.exp(-t * 5.5)
        freq = 110.0 * math.exp(-t * 4.0) + 42.0
        boom_samples.append(0.85 * env * math.sin(2.0 * math.pi * freq * t))
    write_wav(SFX_DIR / "boom.wav", boom_samples, sr)

    # 3. riser.wav (rising tension swell)
    riser_samples = []
    dur = 1.2
    for i in range(int(sr * dur)):
        t = i / sr
        prog = t / dur
        env = (prog ** 2) * 0.6
        freq = 160.0 + (720.0 * (prog ** 2))
        riser_samples.append(env * math.sin(2.0 * math.pi * freq * t))
    write_wav(SFX_DIR / "riser.wav", riser_samples, sr)

    # 4. whoosh.wav (filtered sweep)
    whoosh_samples = []
    dur = 0.35
    for i in range(int(sr * dur)):
        t = i / sr
        prog = t / dur
        env = math.sin(math.pi * prog) * 0.55
        val = (
            math.sin(2.0 * math.pi * (220 + 680 * prog) * t)
            + 0.4 * math.sin(2.0 * math.pi * (440 + 1100 * prog) * t)
        )
        whoosh_samples.append(env * val * 0.5)
    write_wav(SFX_DIR / "whoosh.wav", whoosh_samples, sr)


def generate_ambient_music() -> None:
    """Create a subtle 12-second seamless ambient pad loop for background auto-ducking."""
    sr = 44100
    dur = 12.0
    freqs = (110.0, 164.81, 220.0, 261.63)  # Warm A-minor pad
    samples = []
    for i in range(int(sr * dur)):
        t = i / sr
        lfo = 0.85 + 0.15 * math.sin(2.0 * math.pi * t / 4.0)
        fade = min(1.0, t / 0.5, (dur - t) / 0.5)
        val = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / len(freqs)
        samples.append(val * 0.25 * lfo * fade)
    write_wav(MUSIC_DIR / "podcast_ambient.wav", samples, sr)


def download_montserrat_font() -> None:
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    target = FONTS_DIR / "Montserrat-ExtraBold.ttf"
    if target.exists() and target.stat().st_size > 10_000:
        return
    url = "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-ExtraBold.ttf"
    try:
        urllib.request.urlretrieve(url, str(target))
    except Exception as exc:
        print(f"Could not download Montserrat-ExtraBold.ttf ({exc}); place it manually in {FONTS_DIR}")


if __name__ == "__main__":
    generate_sfx()
    generate_ambient_music()
    download_montserrat_font()
    print("Assets setup complete.")
