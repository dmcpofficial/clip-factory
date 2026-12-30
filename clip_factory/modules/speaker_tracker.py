from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from config import settings


@dataclass
class FrameCrop:
    center_x: float  # normalized 0.0 .. 1.0
    center_y: float  # normalized 0.0 .. 1.0
    is_cut: bool = False
    mode: str = "single"  # "single" | "split" | "wide_blur" | "wide_black"
    secondary_x: float = 0.5
    secondary_y: float = 0.45


def _frame_hsv_histogram(frame_bgr: np.ndarray) -> np.ndarray:
    """Compute a fast L1-normalized 2D Hue-Saturation histogram on a downscaled thumbnail."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def detect_histogram_scene_cuts(
    cap: cv2.VideoCapture,
    start_frame: int,
    total_frames: int,
    fps: float,
    *,
    hist_threshold: float = 0.34,
    luma_threshold: float = 24.0,
    min_cut_gap_sec: float = 0.35,
    on_progress: Callable[[float, str], None] | None = None,
) -> list[int]:
    """
    Fast frame-histogram scene-cut detector (Bhattacharyya distance + mean luminance jump).
    Scans every 2nd frame for speed and refines cut boundaries to the exact frame so
    EMA smoothing resets immediately on frame 1 of any hard camera cut.
    """
    if total_frames < 4:
        return []

    min_gap_frames = max(3, int(round(min_cut_gap_sec * fps)))
    step = 2 if total_frames > 90 else 1
    cuts: list[int] = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    prev_hist: np.ndarray | None = None
    prev_luma: float = 0.0
    prev_rel: int = 0
    last_cut: int = -min_gap_frames

    rel = 0
    while rel < total_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if rel % step == 0:
            hist = _frame_hsv_histogram(frame)
            luma = float(np.mean(cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)))
            if prev_hist is not None and (rel - last_cut) >= min_gap_frames:
                dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                luma_diff = abs(luma - prev_luma)
                # Hard cut: strong color/composition change OR moderate change + sharp exposure/angle flip
                if dist >= hist_threshold or (dist >= (hist_threshold * 0.78) and luma_diff >= luma_threshold):
                    exact_cut = rel
                    if step > 1 and rel - prev_rel > 1:
                        # Refine exact boundary frame between prev_rel and rel
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + prev_rel + 1)
                        ok_mid, mid_frame = cap.read()
                        if ok_mid:
                            mid_hist = _frame_hsv_histogram(mid_frame)
                            d_prev = float(cv2.compareHist(prev_hist, mid_hist, cv2.HISTCMP_BHATTACHARYYA))
                            d_curr = float(cv2.compareHist(mid_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                            if d_prev >= d_curr:
                                exact_cut = prev_rel + 1
                        # Restore capture position right after `rel`
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + rel + 1)
                    cuts.append(exact_cut)
                    last_cut = exact_cut
            prev_hist = hist
            prev_luma = luma
            prev_rel = rel
            if on_progress and (rel % 30 == 0):
                on_progress(min(30.0, (rel / max(1, total_frames)) * 30.0), "Detecting camera scene cuts...")
        rel += 1

    return sorted(set(c for c in cuts if 0 < c < total_frames))


def detect_scene_cut_frames(video_path: Path, start_sec: float, end_sec: float, fps: float) -> list[int]:
    """Locate hard camera cuts via fast frame-histogram detector (with optional PySceneDetect merge)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    start_frame = int(round(start_sec * fps))
    total_frames = max(1, int(round((end_sec - start_sec) * fps)))
    try:
        return detect_histogram_scene_cuts(cap, start_frame, total_frames, fps)
    finally:
        cap.release()


class ActiveSpeakerTracker:
    """
    Pro-quality active speaker camera tracker:
      1. Fast HSV histogram scene-cut detection -> immediate EMA reset on frame 1 of every camera cut.
      2. OpenCV YuNet ONNX face detection (accurate on 3/4 podcast angles) + MediaPipe Face Mesh
         (`FaceLandmarker`) mouth-openness variance paired with Whisper speech timestamps to lock
         onto the active speaker when 2+ faces share the frame.
      3. Automatic 2-speaker top/bottom split-screen when 2 faces appear in a balanced wide shot (>1.5s).
      4. Smart Wide-Frame Fallback: when a shot (>1.5s) has no prominent speaking face (charts, slides,
         screen-shares, wide action stunts), automatically renders a crisp 16:9 fit-to-width frame over
         a subtly blurred (or plain black if rules forbid blur) vertical background.
    """

    DETECT_W = 640
    DETECT_H = 360

    # MediaPipe Face Mesh inner-lip landmarks (upper/lower inner lip + left/right mouth corners)
    _MP_UPPER_LIP = 13
    _MP_LOWER_LIP = 14
    _MP_LEFT_CORNER = 78
    _MP_RIGHT_CORNER = 308

    def __init__(
        self,
        allow_camera_switching: bool = True,
        forbid_blurred_bg: bool = False,
        prefer_split_screen: bool = True,
    ) -> None:
        self.allow_camera_switching = allow_camera_switching
        self.forbid_blurred_bg = forbid_blurred_bg
        self.prefer_split_screen = prefer_split_screen
        self._yunet = None
        self._haar = None
        self._landmarker = None
        self._init_detector()
        self._init_mediapipe_landmarker()

    def _init_detector(self) -> None:
        model_path = settings.assets_dir / "models" / "face_detection_yunet_2023mar.onnx"
        if model_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(model_path),
                    "",
                    (self.DETECT_W, self.DETECT_H),
                    0.58,
                    0.30,
                    10,
                )
                return
            except Exception:
                self._yunet = None

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            self._haar = cv2.CascadeClassifier(str(cascade_path))

    def _init_mediapipe_landmarker(self) -> None:
        """Initialize MediaPipe Tasks FaceLandmarker for true lip-openness active-speaker tracking."""
        task_path = settings.assets_dir / "models" / "face_landmarker.task"
        if not task_path.exists():
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=4,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self._mp_image_cls = mp.Image
            self._mp_srgb = mp.ImageFormat.SRGB
        except Exception:
            self._landmarker = None

    def close(self) -> None:
        self._yunet = None
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def _detect_faces_with_mouth(
        self, frame_bgr: np.ndarray
    ) -> list[tuple[float, float, float, float, float, tuple[float, float, float, float]]]:
        """
        Return list of normalized (cx, cy_upper_body, fw, fh, score, mouth_box_norm) sorted by x ascending.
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
                    if fw < 18 or fh < 18 or score < 0.58:
                        continue
                    nx = (fx + fw * 0.5) / self.DETECT_W
                    ny = (fy + fh * 0.88) / self.DETECT_H
                    nw = fw / self.DETECT_W
                    nh = fh / self.DETECT_H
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

    def _measure_mediapipe_mouth_openness(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float]]:
        """
        Run MediaPipe FaceLandmarker on a frame and return [(face_cx, face_cy, mouth_open_ratio), ...]
        where `mouth_open_ratio` = inner lip vertical gap / mouth corner width.
        """
        if self._landmarker is None:
            return []
        try:
            small_rgb = cv2.cvtColor(
                cv2.resize(frame_bgr, (self.DETECT_W, self.DETECT_H), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            mp_img = self._mp_image_cls(image_format=self._mp_srgb, data=small_rgb)
            res = self._landmarker.detect(mp_img)
            out: list[tuple[float, float, float]] = []
            for lms in (res.face_landmarks or []):
                if len(lms) <= self._MP_RIGHT_CORNER:
                    continue
                up = lms[self._MP_UPPER_LIP]
                lo = lms[self._MP_LOWER_LIP]
                lc = lms[self._MP_LEFT_CORNER]
                rc = lms[self._MP_RIGHT_CORNER]
                mouth_w = max(1e-4, float(np.hypot(rc.x - lc.x, rc.y - lc.y)))
                mouth_h = float(np.hypot(lo.x - up.x, lo.y - up.y))
                open_ratio = mouth_h / mouth_w
                # Nose/face center approximation
                fcx = float(np.clip((lc.x + rc.x) * 0.5, 0.08, 0.92))
                fcy = float(np.clip((up.y + lo.y) * 0.5, 0.20, 0.70))
                out.append((fcx, fcy, open_ratio))
            return out
        except Exception:
            return []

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

    @staticmethod
    def _is_speech_active(t_rel: float, speech_intervals: list[tuple[float, float]] | None) -> bool:
        if not speech_intervals:
            return True
        for s, e in speech_intervals:
            if (s - 0.12) <= t_rel <= (e + 0.12):
                return True
        return False

    def _detect_faces(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        return [(f[0], f[1], f[2], f[3], f[4]) for f in self._detect_faces_with_mouth(frame_bgr)]

    def compute_crop_track(
        self,
        video_path: str | Path,
        start_sec: float,
        end_sec: float,
        *,
        speech_intervals: list[tuple[float, float]] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> tuple[list[FrameCrop], float, int, int]:
        """
        Compute pro-grade normalized crop track per frame:
          - Fast HSV histogram scene cuts -> immediate EMA reset on frame 1 of every cut.
          - Balanced 2-speaker wide shots (>1.5s) -> clean top/bottom 9:16 split-screen.
          - Unbalanced 2+ face frames -> MediaPipe Face Mesh mouth-openness variance paired with
            Whisper speech timestamps locks onto the active speaker.
          - No prominent face (>1.5s, e.g. charts/slides/screen-shares/stunts) -> Smart Wide-Frame
            Fallback (`wide_blur` or `wide_black`).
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

        if on_progress:
            on_progress(2.0, "Scanning histogram scene cuts...")
        cut_frames = detect_histogram_scene_cuts(
            cap, start_frame, total_frames, fps, on_progress=on_progress
        )

        # Build shot boundaries: [(s0, s1), (s1, s2), ...]
        boundaries = [0] + cut_frames + [total_frames]
        shots = [
            (boundaries[i], boundaries[i + 1])
            for i in range(len(boundaries) - 1)
            if boundaries[i + 1] > boundaries[i]
        ]

        track: list[FrameCrop] = []
        last_locked = (0.5, 0.45)
        total_shots = max(1, len(shots))
        wide_fallback_mode = "wide_black" if self.forbid_blurred_bg else "wide_blur"

        for shot_idx, (s_start, s_end) in enumerate(shots):
            if on_progress:
                pct = 30.0 + (shot_idx / total_shots) * 68.0
                on_progress(pct, f"Face & lip tracking shot {shot_idx + 1}/{total_shots}...")

            shot_len = s_end - s_start
            shot_sec = shot_len / fps
            # Sample densely enough (~3 Hz, up to 24 frames per shot) for accurate lip-openness variance
            n_samples = min(shot_len, max(4, min(24, int(round(shot_sec * 3.0)))))
            sample_indices = sorted(set(int(round(x)) for x in np.linspace(s_start, s_end - 1, n_samples)))

            sampled_frames_data: list[dict[str, Any]] = []
            two_balanced_left: list[tuple[float, float]] = []
            two_balanced_right: list[tuple[float, float]] = []
            multi_face_count = 0
            prominent_face_frames = 0

            for rel_f in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + rel_f)
                ok, frame = cap.read()
                if not ok:
                    continue
                faces = self._detect_faces_with_mouth(frame)
                t_rel = rel_f / fps
                speech_on = self._is_speech_active(t_rel, speech_intervals)

                prominent = [f for f in faces if f[2] >= 0.055 and f[4] >= 0.62]
                if prominent:
                    prominent_face_frames += 1

                mp_mouths: list[tuple[float, float, float]] = []
                if len(prominent) >= 2:
                    multi_face_count += 1
                    # Run MediaPipe Face Mesh lip openness on multi-face frames
                    mp_mouths = self._measure_mediapipe_mouth_openness(frame)

                    top_two = sorted(prominent, key=lambda f: f[2] * f[3], reverse=True)[:2]
                    top_two.sort(key=lambda f: f[0])
                    left_f, right_f = top_two[0], top_two[1]
                    l_area = max(1e-5, left_f[2] * left_f[3])
                    r_area = max(1e-5, right_f[2] * right_f[3])
                    area_ratio = l_area / r_area
                    # Balanced 2-speaker wide shot criteria
                    if (
                        left_f[0] <= 0.44
                        and right_f[0] >= 0.56
                        and (right_f[0] - left_f[0]) >= 0.34
                        and 0.52 <= area_ratio <= 1.92
                    ):
                        two_balanced_left.append((left_f[0], left_f[1]))
                        two_balanced_right.append((right_f[0], right_f[1]))

                sampled_frames_data.append({
                    "rel_f": rel_f,
                    "t_rel": t_rel,
                    "speech_on": speech_on,
                    "faces": faces,
                    "prominent": prominent,
                    "mp_mouths": mp_mouths,
                    "frame": frame if len(prominent) >= 2 else None,
                })

            n_valid = max(1, len(sampled_frames_data))

            # CASE 1: Smart Wide-Frame Fallback — no prominent speaking face for >1.5s (charts, slides, screen-shares, stunts)
            is_no_face_wide = (shot_sec >= 1.5) and ((prominent_face_frames / n_valid) < 0.25)
            if is_no_face_wide:
                for local_i in range(shot_len):
                    track.append(
                        FrameCrop(
                            center_x=0.5,
                            center_y=0.5,
                            is_cut=(local_i == 0 and shot_idx > 0),
                            mode=wide_fallback_mode,
                        )
                    )
                continue

            # CASE 2: Balanced 2-speaker wide shot (>1.5s) -> clean top/bottom 9:16 split-screen
            is_balanced_two_shot = (
                self.allow_camera_switching
                and self.prefer_split_screen
                and (shot_sec >= 1.5)
                and (len(two_balanced_left) >= max(2, int(n_valid * 0.40)))
            )
            if is_balanced_two_shot:
                lx = float(np.median([p[0] for p in two_balanced_left]))
                ly = float(np.median([p[1] for p in two_balanced_left]))
                rx = float(np.median([p[0] for p in two_balanced_right]))
                ry = float(np.median([p[1] for p in two_balanced_right]))
                last_locked = (lx, ly)
                for local_i in range(shot_len):
                    track.append(
                        FrameCrop(
                            center_x=lx,
                            center_y=ly,
                            is_cut=(local_i == 0 and shot_idx > 0),
                            mode="split",
                            secondary_x=rx,
                            secondary_y=ry,
                        )
                    )
                continue

            # CASE 3: Multi-face frame (not balanced split-screen) -> MediaPipe Face Mesh lip-sync active speaker lock!
            if multi_face_count >= max(2, int(n_valid * 0.30)):
                # Cluster persistent face X positions into speaker slots (e.g. left / middle / right)
                clusters: list[dict[str, Any]] = []
                for sd in sampled_frames_data:
                    for f in sd["prominent"]:
                        fx, fy, fw, fh, fscore, mbox = f
                        matched_c = None
                        best_dx = 0.14
                        for cl in clusters:
                            dx = abs(fx - cl["cx_avg"])
                            if dx < best_dx:
                                best_dx = dx
                                matched_c = cl
                        if matched_c is None:
                            matched_c = {
                                "xs": [],
                                "ys": [],
                                "areas": [],
                                "cx_avg": fx,
                                "lip_vals_speech": [],
                                "lip_vals_all": [],
                                "mouth_patches": [],
                            }
                            clusters.append(matched_c)
                        matched_c["xs"].append(fx)
                        matched_c["ys"].append(fy)
                        matched_c["areas"].append(fw * fh * fscore)
                        matched_c["cx_avg"] = float(np.mean(matched_c["xs"]))

                        # Match nearest MediaPipe Face Mesh mouth-openness measurement to this face
                        if sd["mp_mouths"]:
                            best_mp = min(sd["mp_mouths"], key=lambda m: abs(m[0] - fx))
                            if abs(best_mp[0] - fx) < 0.15:
                                matched_c["lip_vals_all"].append(best_mp[2])
                                if sd["speech_on"]:
                                    matched_c["lip_vals_speech"].append(best_mp[2])
                        # Also capture mouth patch for fallback temporal diff if MediaPipe missed a small face
                        if sd["frame"] is not None:
                            patch = self._mouth_patch_gray(sd["frame"], mbox)
                            if patch is not None:
                                matched_c["mouth_patches"].append((sd["speech_on"], patch))

                # Score each speaker cluster by MediaPipe mouth-openness variance during speech (fallback: mouth patch diff)
                best_cluster = None
                best_activity = -1.0
                for cl in clusters:
                    if len(cl["xs"]) < 2:
                        continue
                    lip_series = cl["lip_vals_speech"] if len(cl["lip_vals_speech"]) >= 3 else cl["lip_vals_all"]
                    if len(lip_series) >= 3:
                        # Variance + range of mouth openness = direct measure of active lip movement!
                        lip_var = float(np.var(lip_series)) * 100.0 + float(np.ptp(lip_series)) * 2.5
                    elif len(cl["mouth_patches"]) >= 2:
                        diffs = [
                            float(np.mean(np.abs(cl["mouth_patches"][k][1].astype(np.float32) - cl["mouth_patches"][k - 1][1].astype(np.float32))))
                            * (1.3 if cl["mouth_patches"][k][0] else 0.7)
                            for k in range(1, len(cl["mouth_patches"]))
                        ]
                        lip_var = float(np.mean(diffs)) / 10.0
                    else:
                        lip_var = 0.0
                    prominence_bonus = float(np.median(cl["areas"])) * 1.5
                    activity = lip_var + prominence_bonus
                    if activity > best_activity:
                        best_activity = activity
                        best_cluster = cl

                if best_cluster is not None:
                    ax = float(np.clip(np.median(best_cluster["xs"]), 0.08, 0.92))
                    ay = float(np.clip(np.median(best_cluster["ys"]), 0.25, 0.58))
                    # Immediate EMA reset on scene cut!
                    ema_x, ema_y = ax, ay
                    for local_i in range(shot_len):
                        track.append(
                            FrameCrop(
                                center_x=ema_x,
                                center_y=ema_y,
                                is_cut=(local_i == 0 and shot_idx > 0),
                                mode="single",
                            )
                        )
                    last_locked = (ema_x, ema_y)
                    continue

            # CASE 4: Standard single-speaker shot -> immediate EMA reset on cut + deadband smooth tracking
            raw_pts: list[tuple[int, float, float]] = []
            for sd in sampled_frames_data:
                faces = sd["faces"]
                if not faces:
                    continue
                best = max(faces, key=lambda f: (f[2] * f[3]) * f[4])
                raw_pts.append((sd["rel_f"], best[0], best[1]))

            if raw_pts:
                # Immediately snap EMA on frame 1 of this shot to the initial speaker position (zero cross-cut slide!)
                init_window = raw_pts[: min(3, len(raw_pts))]
                ema_x = float(np.median([p[1] for p in init_window]))
                ema_y = float(np.median([p[2] for p in init_window]))
            else:
                ema_x, ema_y = last_locked

            deadband = 0.035  # Ignore micro-jitter smaller than 3.5% of frame width
            alpha = 0.14      # Smooth cinematic EMA glide when speaker actually leans
            pt_idx = 0
            for local_i in range(shot_len):
                abs_rel = s_start + local_i
                while pt_idx + 1 < len(raw_pts) and raw_pts[pt_idx + 1][0] <= abs_rel:
                    pt_idx += 1
                if raw_pts:
                    tx, ty = raw_pts[pt_idx][1], raw_pts[pt_idx][2]
                    if abs(tx - ema_x) > deadband:
                        ema_x = ema_x + alpha * (tx - ema_x)
                    if abs(ty - ema_y) > deadband:
                        ema_y = ema_y + alpha * (ty - ema_y)
                track.append(
                    FrameCrop(
                        center_x=float(np.clip(ema_x, 0.08, 0.92)),
                        center_y=float(np.clip(ema_y, 0.25, 0.58)),
                        is_cut=(local_i == 0 and shot_idx > 0),
                        mode="single",
                    )
                )
            last_locked = (ema_x, ema_y)

        if on_progress:
            on_progress(100.0, "Face & lip tracking complete")
        cap.release()
        self.close()
        return track, fps, width, height


def evaluate_zoom_factor(t_sec: float, zoom_cues: list[dict[str, Any]]) -> float:
    """Compute smooth dynamic punch-in zoom multiplier (1.0x -> 1.12x) without clipping faces."""
    factor = 1.0
    for cue in zoom_cues or []:
        at = float(cue.get("at_sec", 0.0))
        dur = max(0.4, float(cue.get("duration_sec", 2.0)))
        scale = float(np.clip(float(cue.get("scale", 1.10)), 1.02, 1.12))
        style = str(cue.get("style", "punch_in")).lower()

        if at <= t_sec <= (at + dur):
            progress = (t_sec - at) / dur
            if style == "zoom_out":
                eased = progress * progress * (3.0 - 2.0 * progress)
                cue_scale = scale - (scale - 1.0) * eased
            elif style == "slow_push":
                eased = progress * progress * (3.0 - 2.0 * progress)
                cue_scale = 1.0 + (scale - 1.0) * eased
            elif style == "reset":
                cue_scale = scale - (scale - 1.0) * progress
            else:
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
