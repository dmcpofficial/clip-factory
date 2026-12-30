from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

# Prevent Windows hf-xet download hangs and symlink warnings on HuggingFace Hub
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from config import settings


class TranscriptionAbortedError(Exception):
    """Raised when an active transcription is paused or deleted by the user."""


def _register_nvidia_dll_dirs() -> None:
    """Register pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL folders on Windows."""
    if sys.platform != "win32":
        return
    try:
        import site
        roots = [Path(sys.prefix) / "Lib" / "site-packages"]
        for sp in site.getsitepackages():
            p = Path(sp)
            if p not in roots:
                roots.append(p)
        added: list[str] = []
        for root in roots:
            nv_root = root / "nvidia"
            if not nv_root.is_dir():
                continue
            for sub in ("cublas", "cudnn", "cuda_runtime"):
                bin_dir = nv_root / sub / "bin"
                if bin_dir.is_dir():
                    bin_str = str(bin_dir)
                    if hasattr(os, "add_dll_directory"):
                        try:
                            os.add_dll_directory(bin_str)
                        except OSError:
                            pass
                    if bin_str not in os.environ.get("PATH", ""):
                        added.append(bin_str)
        if added:
            os.environ["PATH"] = ";".join(added) + ";" + os.environ.get("PATH", "")
    except Exception:
        pass


_register_nvidia_dll_dirs()

_MODEL_CACHE: dict[str, Any] = {}


def _cuda_runtime_available() -> bool:
    """Verify ctranslate2 sees a CUDA GPU AND required CUDA 12 runtime DLLs are loadable."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            return False
        if sys.platform == "win32":
            ctypes.WinDLL("cublas64_12.dll")
        return True
    except Exception:
        return False


def _resolve_device_and_compute() -> tuple[str, str]:
    pref = settings.whisper_device.strip().lower()
    compute = settings.whisper_compute_type.strip().lower() or "int8"

    if pref == "cpu":
        return "cpu", "int8"

    if pref in ("auto", "cuda") and _cuda_runtime_available():
        return "cuda", compute

    return "cpu", "int8"


def _get_whisper_model(force_cpu: bool = False):
    from faster_whisper import WhisperModel

    device, compute_type = ("cpu", "int8") if force_cpu else _resolve_device_and_compute()
    cache_key = f"{settings.whisper_model}:{device}:{compute_type}"
    if cache_key not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[cache_key] = WhisperModel(
                settings.whisper_model,
                device=device,
                compute_type=compute_type,
            )
        except Exception:
            # Safe CPU fallback if CUDA libraries/drivers are incomplete
            fallback_key = f"{settings.whisper_model}:cpu:int8"
            if fallback_key not in _MODEL_CACHE:
                _MODEL_CACHE[fallback_key] = WhisperModel(
                    settings.whisper_model,
                    device="cpu",
                    compute_type="int8",
                )
            return _MODEL_CACHE[fallback_key]
    return _MODEL_CACHE[cache_key]


def _extract_audio_wav(video_path: Path, wav_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found in PATH.")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {res.stderr[-400:]}")
    return wav_path


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(sec))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def transcribe_video(
    video_path: str | Path,
    source_video_id: int,
    on_progress: Callable[[float, str], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    initial_prompt: str | None = None,
    media_id: str | None = None,
) -> Path:
    """Transcribe a video with word-level timestamps and export JSON (with instant abort support)."""
    if should_abort and should_abort():
        raise TranscriptionAbortedError("Transcription aborted before start")

    settings.ensure_directories()
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video not found: {vpath}")

    temp_wav = settings.transcripts_dir / f"src_{source_video_id}_16k.wav"
    out_json = settings.transcripts_dir / f"src_{source_video_id}.json"

    if on_progress:
        on_progress(2.0, "Extracting 16kHz audio...")
    _extract_audio_wav(vpath, temp_wav)
    if should_abort and should_abort():
        if temp_wav.exists():
            temp_wav.unlink(missing_ok=True)
        raise TranscriptionAbortedError("Transcription aborted after audio extraction")
    try:
        def _run_transcription(force_cpu: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
            if should_abort and should_abort():
                raise TranscriptionAbortedError("Transcription aborted before model load")
            dev_label = "CPU" if force_cpu else _resolve_device_and_compute()[0].upper()
            if on_progress:
                on_progress(5.0, f"Loading Whisper model on {dev_label}...")
            model = _get_whisper_model(force_cpu=force_cpu)
            transcribe_kwargs: dict[str, Any] = {
                "word_timestamps": True,
                "vad_filter": True,
                "vad_parameters": {"min_silence_duration_ms": 400},
            }
            if initial_prompt and initial_prompt.strip():
                transcribe_kwargs["initial_prompt"] = initial_prompt.strip()[:400]
            segments_iter, info_obj = model.transcribe(
                str(temp_wav),
                **transcribe_kwargs,
            )
            total_dur = float(getattr(info_obj, "duration", 0.0) or 0.0)
            segs: list[dict[str, Any]] = []
            wrds: list[dict[str, Any]] = []
            for seg in segments_iter:
                if should_abort and should_abort():
                    raise TranscriptionAbortedError("Transcription paused or deleted by user")
                seg_words = []
                for w in seg.words or []:
                    word_entry = {
                        "word": w.word.strip(),
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "probability": round(float(getattr(w, "probability", 1.0)), 3),
                    }
                    if word_entry["word"]:
                        seg_words.append(word_entry)
                        wrds.append(word_entry)
                segs.append(
                    {
                        "id": seg.id,
                        "start": round(float(seg.start), 3),
                        "end": round(float(seg.end), 3),
                        "text": seg.text.strip(),
                        "words": seg_words,
                    }
                )
                if on_progress and total_dur > 0:
                    pct = min(99.0, 5.0 + (float(seg.end) / total_dur) * 94.0)
                    on_progress(pct, f"[{dev_label}] {_fmt_mmss(float(seg.end))} / {_fmt_mmss(total_dur)} transcribed")
            return segs, wrds, info_obj

        try:
            segments_out, words_out, info = _run_transcription(force_cpu=False)
        except RuntimeError as exc:
            err_lower = str(exc).lower()
            if any(k in err_lower for k in ("cublas", "cudnn", "cuda")):
                segments_out, words_out, info = _run_transcription(force_cpu=True)
            else:
                raise

        payload = {
            "source_video_id": source_video_id,
            "media_id": str(media_id or ""),
            "language": getattr(info, "language", "en"),
            "duration_sec": round(float(getattr(info, "duration", 0.0) or 0.0), 3),
            "segments": segments_out,
            "words": words_out,
        }
        txt_payload = json.dumps(payload, indent=2, ensure_ascii=False)
        out_json.write_text(txt_payload, encoding="utf-8")
        if media_id and str(media_id).strip():
            mid_safe = "".join(c for c in str(media_id).strip() if c.isalnum() or c in ("_", "-"))[:64]
            if mid_safe:
                (settings.transcripts_dir / f"{mid_safe}.json").write_text(txt_payload, encoding="utf-8")
        if on_progress:
            on_progress(100.0, f"Transcribed {len(words_out)} words")
        return out_json
    finally:
        if temp_wav.exists():
            temp_wav.unlink(missing_ok=True)
