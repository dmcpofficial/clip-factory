from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import settings


@dataclass
class FrameCrop:
    center_x: float  # normalized 0.0 .. 1.0
    center_y: float  # normalized 0.0 .. 1.0
    is_cut: bool = False
    mode: str = "single"  # "single" | "split" (parallel top/bottom 2-speaker view)
    secondary_x: float = 0.5
    secondary_y: float = 0.45


def detect_scene_cut_frames(video_path: Path, start_sec: float, end_sec: float, fps: float) -> list[int]:
    """Use PySceneDetect ContentDetector to locate hard camera cuts within [start_sec, end_sec]."""
    cut_frames: list[int] = []
    try:
        from scenedetect import ContentDetector, SceneManager, open_video

        video = open_video(str(video_path))
        video.seek(start_sec)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=27.0))
        scene_manager.detect_scenes(video=video, end_time=end_sec)
        scenes = scene_manager.get_scene_list()
        start_frame = int(round(start_sec * fps))
        for scene_start, _scene_end in scenes[1:]:
            rel_frame = max(0, scene_start.get_frames() - start_frame)
            cut_frames.append(rel_frame)
    except Exception:
        pass
    return sorted(set(cut_frames))


class ActiveSpeakerTracker:
    """
    Tripod-locked face + upper-body camera tracker using OpenCV YuNet ONNX.
    - Detects 3/4 profile podcast faces accurately (no Haar Cascade wobble).
    - Computes per-shot median framing to eliminate micro-shaking completely.
    - Detects 2-person wide shots and produces clean parallel split-screen / reaction cutaways.
    """

    DETECT_W = 640
    DETECT_H = 360

    def __init__(self, allow_camera_switching: bool = True) -> None:
        self.allow_camera_switching = allow_camera_switching
        self._yunet = None
        self._haar = None
        self._init_detector()

    def _init_detector(self) -> None:
        model_path = settings.assets_dir / "models" / "face_detection_yunet_2023mar.onnx"
        if model_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(model_path),
                    "",
                    (self.DETECT_W, self.DETECT_H),
                    0.60,
                    0.30,
                    10,
                )
                return
            except Exception:
                self._yunet = None

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            self._haar = cv2.CascadeClassifier(str(cascade_path))

    def close(self) -> None:
        self._yunet = None

    def _detect_faces_with_mouth(
        self, frame_bgr: np.ndarray
    ) -> list[tuple[float, float, float, float, float, tuple[float, float, float, float]]]:
        """
        Return list of normalized (cx, cy_upper_body, fw, fh, score, mouth_box_norm) sorted by x ascending.
        Uses YuNet's mouth corner landmarks (f[10..13]) when available for true active-speaker lip tracking.
        """
        h, w = frame_bgr.shape[:2]
        if w == 0 or h == 0:
            return []

        results: list[tuple[float, float, float, float, float, tuple[float, float, float, float]]] = []

        if self._yunet is not None:
            small = cv2.resize(frame_bgr, (self.DETECT_W, self.DETECT_H))
            _, faces = self._yunet.detect(small)
            if faces is not None:
                for f in faces:
                    fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                    score = float(f[14])
                    if fw < 18 or fh < 18 or score < 0.60:
                        continue
                    nx = (fx + fw * 0.5) / self.DETECT_W
                    ny = (fy + fh * 0.88) / self.DETECT_H
                    nw = fw / self.DETECT_W
                    nh = fh / self.DETECT_H
                    # YuNet landmarks: f[10],f[11] = right mouth corner; f[12],f[13] = left mouth corner
                    if len(f) >= 14 and f[10] > 0 and f[12] > 0:
                        mcx = ((float(f[10]) + float(f[12])) * 0.5) / self.DETECT_W
                        mcy = ((float(f[11]) + float(f[13])) * 0.5) / self.DETECT_H
                        mw = max(nw * 0.42, abs(float(f[12]) - float(f[10])) / self.DETECT_W * 1.6)
                        mh = max(nh * 0.24, mw * 0.55)
                    else:
                        mcx = nx
                        mcy = (fy + fh * 0.74) / self.DETECT_H
                        mw = nw * 0.45
                        mh = nh * 0.25
                    mouth_box = (
                        float(np.clip(mcx - mw * 0.5, 0.0, 0.96)),
                        float(np.clip(mcy - mh * 0.5, 0.0, 0.96)),
                        float(np.clip(mw, 0.02, 0.25)),
                        float(np.clip(mh, 0.02, 0.20)),
                    )
                    results.append((
                        float(np.clip(nx, 0.08, 0.92)),
                        float(np.clip(ny, 0.25, 0.58)),
                        nw,
                        nh,
                        score,
                        mouth_box,
                    ))
            results.sort(key=lambda r: r[0])
            return results

        if self._haar is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6, minSize=(56, 56))
            for (fx, fy, fw, fh) in faces:
                nx = (fx + fw * 0.5) / w
                ny = (fy + fh * 0.88) / h
                mouth_box = (
                    float(np.clip((fx + fw * 0.25) / w, 0.0, 0.96)),
                    float(np.clip((fy + fh * 0.62) / h, 0.0, 0.96)),
                    float(np.clip((fw * 0.5) / w, 0.02, 0.25)),
                    float(np.clip((fh * 0.26) / h, 0.02, 0.20)),
                )
                results.append((
                    float(np.clip(nx, 0.08, 0.92)),
                    float(np.clip(ny, 0.25, 0.58)),
                    fw / w,
                    fh / h,
                    0.75,
                    mouth_box,
                ))
            results.sort(key=lambda r: r[0])
        return results

    @staticmethod
    def _mouth_patch_gray(frame_bgr: np.ndarray, mouth_box: tuple[float, float, float, float]) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        x1 = max(0, int(round(mouth_box[0] * w)))
        y1 = max(0, int(round(mouth_box[1] * h)))
        x2 = min(w, int(round((mouth_box[0] + mouth_box[2]) * w)))
        y2 = min(h, int(round((mouth_box[1] + mouth_box[3]) * h)))
        if (x2 - x1) < 6 or (y2 - y1) < 4:
            return None
        roi = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        return cv2.resize(roi, (32, 20), interpolation=cv2.INTER_AREA)

    def _detect_faces(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        return [(f[0], f[1], f[2], f[3], f[4]) for f in self._detect_faces_with_mouth(frame_bgr)]

    def compute_crop_track(
        self,
        video_path: str | Path,
        start_sec: float,
        end_sec: float,
    ) -> tuple[list[FrameCrop], float, int, int]:
        """
        Compute tripod-locked, zero-shake normalized crop crops per frame.
        - Locks each camera shot to the median face/upper-body center (zero micro-jitter).
        - On 2-person wide shots, switches cleanly between speaker & parallel split-screen / other party.
        """
        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {vpath}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

        start_frame = int(round(start_sec * fps))
        total_frames = max(1, int(round((end_sec - start_sec) * fps)))
        cut_frames = [c for c in detect_scene_cut_frames(vpath, start_sec, end_sec, fps) if 0 < c < total_frames]

        # Build shot boundaries: [(s0, s1), (s1, s2), ...]
        boundaries = [0] + cut_frames + [total_frames]
        shots = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1) if boundaries[i + 1] > boundaries[i]]

        track: list[FrameCrop] = []
        last_locked = (0.5, 0.45)

        for shot_idx, (s_start, s_end) in enumerate(shots):
            shot_len = s_end - s_start
            # Sample up to 16 frames evenly across this shot
            n_samples = min(shot_len, max(3, min(16, shot_len // max(1, int(fps * 0.4)))))
            sample_indices = sorted(set(int(round(x)) for x in np.linspace(s_start, s_end - 1, n_samples)))

            single_pts: list[tuple[float, float]] = []
            two_person_left: list[tuple[float, float]] = []
            two_person_right: list[tuple[float, float]] = []
            left_mouth_boxes: list[tuple[float, float, float, float]] = []
            right_mouth_boxes: list[tuple[float, float, float, float]] = []

            for rel_f in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + rel_f)
                ok, frame = cap.read()
                if not ok:
                    continue
                faces = self._detect_faces_with_mouth(frame)
                if not faces:
                    continue

                if len(faces) >= 2:
                    # Pick the two largest foreground faces (reject tiny background posters/reflections)
                    fg_faces = [f for f in faces if f[2] >= 0.065 and f[4] >= 0.68]
                    if len(fg_faces) >= 2:
                        top_two = sorted(fg_faces, key=lambda f: f[2] * f[3], reverse=True)[:2]
                        top_two.sort(key=lambda f: f[0])
                        left_f, right_f = top_two[0], top_two[1]
                        l_area = max(1e-5, left_f[2] * left_f[3])
                        r_area = max(1e-5, right_f[2] * right_f[3])
                        area_ratio = l_area / r_area
                        # Require 2 distinct speakers on opposite halves (never the same person!)
                        if (
                            left_f[0] <= 0.44
                            and right_f[0] >= 0.56
                            and (right_f[0] - left_f[0]) >= 0.34
                            and 0.45 <= area_ratio <= 2.2
                        ):
                            two_person_left.append((left_f[0], left_f[1]))
                            two_person_right.append((right_f[0], right_f[1]))
                            left_mouth_boxes.append(left_f[5])
                            right_mouth_boxes.append(right_f[5])
                            continue

                # Single dominant face (largest area * confidence)
                best = max(faces, key=lambda f: (f[2] * f[3]) * f[4])
                single_pts.append((best[0], best[1]))

            is_two_shot = len(two_person_left) >= max(2, int(len(sample_indices) * 0.35))

            if is_two_shot and self.allow_camera_switching:
                lx = float(np.median([p[0] for p in two_person_left]))
                ly = float(np.median([p[1] for p in two_person_left]))
                rx = float(np.median([p[0] for p in two_person_right]))
                ry = float(np.median([p[1] for p in two_person_right]))
                last_locked = (lx, ly)

                # Compute median mouth ROIs for true lip-motion active-speaker detection!
                l_mbox = tuple(float(np.median([b[i] for b in left_mouth_boxes])) for i in range(4))
                r_mbox = tuple(float(np.median([b[i] for b in right_mouth_boxes])) for i in range(4))

                # Measure lip-motion energy in ~2.2s speaker windows (hysteresis prevents rapid flickering)
                win_frames = max(int(fps * 2.2), 1)
                n_wins = max(1, (shot_len + win_frames - 1) // win_frames)
                win_modes: list[str] = []
                for wi in range(n_wins):
                    w0 = s_start + wi * win_frames
                    w1 = min(s_end - 1, w0 + win_frames - 1)
                    # Sample 4 quick pairs inside this 2.2s window to compare Left vs Right lip motion
                    pts = sorted(set(int(round(x)) for x in np.linspace(w0, w1, min(6, max(2, w1 - w0 + 1)))))
                    l_energy = 0.0
                    r_energy = 0.0
                    prev_lp = None
                    prev_rp = None
                    for rf in pts:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + rf)
                        ok_m, fr_m = cap.read()
                        if not ok_m:
                            continue
                        lp = self._mouth_patch_gray(fr_m, l_mbox)
                        rp = self._mouth_patch_gray(fr_m, r_mbox)
                        if lp is not None and prev_lp is not None:
                            l_energy += float(np.mean(cv2.absdiff(lp, prev_lp)))
                        if rp is not None and prev_rp is not None:
                            r_energy += float(np.mean(cv2.absdiff(rp, prev_rp)))
                        prev_lp, prev_rp = lp, rp

                    # Decide active speaker: >25% lip-motion advantage locks onto speaker; tied/both talking -> split!
                    if l_energy > (r_energy * 1.25 + 1.5):
                        win_modes.append("left")
                    elif r_energy > (l_energy * 1.25 + 1.5):
                        win_modes.append("right")
                    else:
                        win_modes.append("split")

                prev_mode = ""
                for local_i in range(shot_len):
                    wi = min(n_wins - 1, local_i // win_frames)
                    m_choice = win_modes[wi]
                    is_cut = (local_i == 0 and shot_idx > 0) or (local_i > 0 and m_choice != prev_mode)
                    prev_mode = m_choice
                    if m_choice == "split":
                        track.append(FrameCrop(
                            center_x=lx,
                            center_y=ly,
                            is_cut=is_cut,
                            mode="split",
                            secondary_x=rx,
                            secondary_y=ry,
                        ))
                    elif m_choice == "left":
                        track.append(FrameCrop(center_x=lx, center_y=ly, is_cut=is_cut, mode="single"))
                    else:
                        track.append(FrameCrop(center_x=rx, center_y=ry, is_cut=is_cut, mode="single"))
            else:
                # Tripod-locked single-speaker framing (rock-steady median position)
                all_pts = single_pts or two_person_left or two_person_right
                if all_pts:
                    mx = float(np.median([p[0] for p in all_pts]))
                    my = float(np.median([p[1] for p in all_pts]))
                    last_locked = (mx, my)
                else:
                    mx, my = last_locked

                for local_i in range(shot_len):
                    track.append(
                        FrameCrop(
                            center_x=mx,
                            center_y=my,
                            is_cut=(local_i == 0 and shot_idx > 0),
                            mode="single",
                        )
                    )

        cap.release()
        self.close()
        return track, fps, width, height


def evaluate_zoom_factor(t_sec: float, zoom_cues: list[dict[str, Any]]) -> float:
    """Compute subtle, face-safe zoom multiplier (capped at 1.09x so faces are never trimmed)."""
    factor = 1.0
    for cue in zoom_cues or []:
        at = float(cue.get("at_sec", 0.0))
        dur = max(0.4, float(cue.get("duration_sec", 2.0)))
        # Keep zoom gentle (max 1.09x) so close-up podcast faces are never clipped
        scale = float(np.clip(float(cue.get("scale", 1.07)), 1.02, 1.09))
        style = str(cue.get("style", "punch_in")).lower()

        if at <= t_sec <= (at + dur):
            progress = (t_sec - at) / dur
            # Smoothstep helper for zero harsh jerks
            if style == "zoom_out":
                # Starts punched in, smoothly zooms out to 1.0
                eased = progress * progress * (3.0 - 2.0 * progress)
                cue_scale = scale - (scale - 1.0) * eased
            elif style == "slow_push":
                eased = progress * progress * (3.0 - 2.0 * progress)
                cue_scale = 1.0 + (scale - 1.0) * eased
            elif style == "reset":
                cue_scale = scale - (scale - 1.0) * progress
            else:
                # punch_in: crisp smooth ease-in (first 18%), hold, smooth ease-out (last 28%)
                if progress < 0.18:
                    p = progress / 0.18
                    eased = p * p * (3.0 - 2.0 * p)
                    cue_scale = 1.0 + (scale - 1.0) * eased
                elif progress > 0.72:
                    p = (1.0 - progress) / 0.28
                    eased = p * p * (3.0 - 2.0 * p)
                    cue_scale = 1.0 + (scale - 1.0) * eased
                else:
                    cue_scale = scale
            factor = max(factor, cue_scale)
    return factor
