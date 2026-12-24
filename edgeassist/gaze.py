"""Observation-only head-pose-compensated gaze estimation helpers."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Literal, Protocol, Sequence

Gaze = Literal["left", "center", "right", "unknown"]

POSE_LANDMARK_IDS = (1, 152, 263, 33, 287, 57)
MODEL_POINTS_3D = (
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1),
)
EYE_SPECS = (
    (468, 33, 133, 160, 144, 158, 153),
    (473, 362, 263, 387, 373, 385, 380),
)


class Landmark(Protocol):
    x: float
    y: float


def _point(landmarks: Sequence[Landmark], index: int) -> tuple[float, float]:
    try:
        x, y = landmarks[index].x, landmarks[index].y
    except IndexError as exc:
        raise ValueError(f"missing face landmark {index}") from exc
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError(f"face landmark {index} must have finite coordinates")
    return x, y


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def compute_binocular_metrics(landmarks: Sequence[Landmark]) -> tuple[float, float]:
    """Return image-left-to-right iris position and mean two-pair eye aspect ratio."""
    gaze_ratios: list[float] = []
    eye_aspect_ratios: list[float] = []
    for iris_id, corner_a, corner_b, v1a, v1b, v2a, v2b in EYE_SPECS:
        iris = _point(landmarks, iris_id)
        corner1 = _point(landmarks, corner_a)
        corner2 = _point(landmarks, corner_b)
        left_x, right_x = sorted((corner1[0], corner2[0]))
        width = right_x - left_x
        if width <= 1e-5:
            raise ValueError("eye corner landmarks must have distinct horizontal positions")
        gaze_ratios.append(min(1.0, max(0.0, (iris[0] - left_x) / width)))

        vertical1 = _distance(_point(landmarks, v1a), _point(landmarks, v1b))
        vertical2 = _distance(_point(landmarks, v2a), _point(landmarks, v2b))
        eye_aspect_ratios.append((vertical1 + vertical2) / (2.0 * width))

    return sum(gaze_ratios) / 2.0, sum(eye_aspect_ratios) / 2.0


def estimate_head_pose(
    landmarks: Sequence[Landmark], image_width: int, image_height: int
) -> tuple[float, float]:
    """Estimate yaw and pitch in degrees using an approximate camera matrix."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")

    import cv2
    import numpy as np

    image_points = np.asarray(
        [
            (_point(landmarks, index)[0] * image_width,
             _point(landmarks, index)[1] * image_height)
            for index in POSE_LANDMARK_IDS
        ],
        dtype=np.float64,
    )
    focal_length = float(image_width)
    camera_matrix = np.asarray(
        [
            [focal_length, 0.0, image_width / 2.0],
            [0.0, focal_length, image_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    success, rotation_vector, _ = cv2.solvePnP(
        np.asarray(MODEL_POINTS_3D, dtype=np.float64),
        image_points,
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise RuntimeError("head-pose estimation failed")

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
    return float(angles[1]), float(angles[0])


def compensate_gaze_x(raw_gaze_x: float, yaw_degrees: float, gain: float = 0.0045) -> float:
    """Apply the configurable linear yaw correction and clamp to the eye range."""
    if not all(math.isfinite(value) for value in (raw_gaze_x, yaw_degrees, gain)):
        raise ValueError("gaze, yaw, and compensation gain must be finite")
    if not 0.0 <= raw_gaze_x <= 1.0:
        raise ValueError("raw gaze must be normalized between 0 and 1")
    return min(1.0, max(0.0, raw_gaze_x - gain * yaw_degrees))


def classify_gaze(
    gaze_x: float,
    eye_aspect_ratio: float,
    *,
    blink_threshold: float = 0.16,
    left_threshold: float = 0.42,
    right_threshold: float = 0.58,
) -> Gaze:
    """Classify a gaze observation; closed eyes are unknown, never a stop command."""
    if not all(
        math.isfinite(value)
        for value in (gaze_x, eye_aspect_ratio, blink_threshold, left_threshold, right_threshold)
    ):
        raise ValueError("gaze thresholds and measurements must be finite")
    if not 0.0 <= gaze_x <= 1.0:
        raise ValueError("gaze must be normalized between 0 and 1")
    if blink_threshold < 0.0:
        raise ValueError("blink_threshold must be non-negative")
    if not 0.0 <= left_threshold < right_threshold <= 1.0:
        raise ValueError("gaze thresholds must satisfy 0 <= left < right <= 1")
    if eye_aspect_ratio < blink_threshold:
        return "unknown"
    if gaze_x < left_threshold:
        return "left"
    if gaze_x > right_threshold:
        return "right"
    return "center"


class GazeDwellFilter:
    """Require stable gaze observations before changing the reported direction."""

    def __init__(self, dwell_seconds: float = 0.30) -> None:
        if not math.isfinite(dwell_seconds) or dwell_seconds < 0:
            raise ValueError("dwell_seconds must be finite and non-negative")
        self.dwell_seconds = dwell_seconds
        self.confirmed: Gaze = "unknown"
        self._candidate: Gaze = "unknown"
        self._candidate_since: float | None = None

    def update(self, gaze: Gaze, now: float) -> Gaze:
        if gaze not in ("left", "center", "right", "unknown"):
            raise ValueError("invalid gaze label")
        if not math.isfinite(now):
            raise ValueError("now must be finite")
        if gaze == "unknown":
            self._candidate = "unknown"
            self._candidate_since = None
            self.confirmed = "unknown"
            return self.confirmed
        if gaze != self._candidate:
            self._candidate = gaze
            self._candidate_since = now
        if self._candidate_since is not None and now - self._candidate_since >= self.dwell_seconds:
            self.confirmed = gaze
        return self.confirmed


def run_camera(camera_index: int = 0, log_file: str | Path = "gaze_3d_benchmark_log.csv") -> None:
    """Run a local webcam demo; logs and displays observations without sending commands."""
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open camera {camera_index}")

    dwell_filter = GazeDwellFilter()
    try:
        with mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.75,
        ) as face_mesh, open(log_file, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                ("timestamp", "latency_ms", "head_yaw_deg", "head_pitch_deg",
                 "raw_gaze_x", "compensated_gaze_x", "avg_ear", "gaze")
            )
            print("Observation-only gaze demo. Press 'q' to quit.")
            while True:
                started = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                now = time.monotonic()
                yaw = pitch = 0.0
                raw_x = compensated_x = 0.5
                ear = 0.0
                gaze: Gaze = "unknown"

                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    yaw, pitch = estimate_head_pose(landmarks, width, height)
                    raw_x, ear = compute_binocular_metrics(landmarks)
                    compensated_x = compensate_gaze_x(raw_x, yaw)
                    gaze = classify_gaze(compensated_x, ear)

                gaze = dwell_filter.update(gaze, now)
                latency_ms = (time.perf_counter() - started) * 1000.0
                writer.writerow(
                    (round(time.time(), 3), round(latency_ms, 2), round(yaw, 2), round(pitch, 2),
                     round(raw_x, 4), round(compensated_x, 4), round(ear, 4), gaze)
                )
                cv2.putText(
                    frame, f"GAZE: {gaze} | Yaw: {yaw:+.1f} deg", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )
                cv2.putText(
                    frame, f"RawX: {raw_x:.3f} -> CompX: {compensated_x:.3f} | {latency_ms:.1f}ms",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                cv2.imshow("EdgeAssist Head-Pose-Compensated Gaze (Observation Only)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_camera()
