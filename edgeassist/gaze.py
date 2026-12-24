"""Observation-only head-pose-compensated gaze estimation helpers."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from dataclasses import dataclass
import json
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
CALIBRATION_TYPE = "edgeassist.gaze-calibration.v2"
CALIBRATION_TARGETS = {ord("1"): 0.2, ord("2"): 0.5, ord("3"): 0.8}


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class Landmark(Protocol):
    x: float
    y: float


@dataclass(frozen=True)
class CalibrationSample:
    target_x: float
    raw_gaze_x: float
    yaw_degrees: float

    def __post_init__(self) -> None:
        if not _is_finite_number(self.target_x) or not 0.0 <= self.target_x <= 1.0:
            raise ValueError("target_x must be finite and normalized between 0 and 1")
        if not _is_finite_number(self.raw_gaze_x) or not 0.0 <= self.raw_gaze_x <= 1.0:
            raise ValueError("raw_gaze_x must be finite and normalized between 0 and 1")
        if not _is_finite_number(self.yaw_degrees):
            raise ValueError("yaw_degrees must be finite")


@dataclass(frozen=True)
class GazeCalibration:
    intercept: float
    gaze_gain: float
    yaw_gain: float
    left_threshold: float
    right_threshold: float
    rmse: float
    validation_rmse: float
    sample_count: int

    def __post_init__(self) -> None:
        values = (
            self.intercept,
            self.gaze_gain,
            self.yaw_gain,
            self.left_threshold,
            self.right_threshold,
            self.rmse,
            self.validation_rmse,
        )
        if not all(_is_finite_number(value) for value in values):
            raise ValueError("calibration values must be finite")
        if not 0.0 <= self.left_threshold < self.right_threshold <= 1.0:
            raise ValueError("calibration thresholds must be normalized and ordered")
        if (
            self.rmse < 0.0
            or self.validation_rmse < 0.0
            or isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < 9
        ):
            raise ValueError("calibration requires at least 9 samples and non-negative RMSE")

    @classmethod
    def fit(cls, samples: Sequence[CalibrationSample]) -> GazeCalibration:
        if len(samples) < 9:
            raise ValueError("at least 9 calibration samples are required")
        target_positions = sorted({sample.target_x for sample in samples})
        if len(target_positions) != 3:
            raise ValueError("samples must contain exactly 3 distinct target positions")
        if any(sum(sample.target_x == target for sample in samples) < 3 for target in target_positions):
            raise ValueError("at least 3 samples are required for each target position")

        coefficients = _fit_linear_model(samples)
        rmse = _root_mean_square_error(samples, coefficients)
        validation_squared_error = 0.0
        for index, sample in enumerate(samples):
            training_samples = samples[:index] + samples[index + 1 :]
            validation_coefficients = _fit_linear_model(training_samples)
            prediction = _predict_target(sample, validation_coefficients)
            validation_squared_error += (prediction - sample.target_x) ** 2
        validation_rmse = math.sqrt(validation_squared_error / len(samples))
        left_threshold = (target_positions[0] + target_positions[1]) / 2.0
        right_threshold = (target_positions[1] + target_positions[2]) / 2.0
        return cls(
            intercept=coefficients[0],
            gaze_gain=coefficients[1],
            yaw_gain=coefficients[2] / 30.0,
            left_threshold=left_threshold,
            right_threshold=right_threshold,
            rmse=rmse,
            validation_rmse=validation_rmse,
            sample_count=len(samples),
        )

    def apply(self, raw_gaze_x: float, yaw_degrees: float) -> float:
        if not math.isfinite(raw_gaze_x) or not 0.0 <= raw_gaze_x <= 1.0:
            raise ValueError("raw_gaze_x must be finite and normalized between 0 and 1")
        if not math.isfinite(yaw_degrees):
            raise ValueError("yaw_degrees must be finite")
        calibrated = self.intercept + self.gaze_gain * raw_gaze_x + self.yaw_gain * yaw_degrees
        return min(1.0, max(0.0, calibrated))

    def save(self, path: str | Path) -> None:
        payload = {
            "type": CALIBRATION_TYPE,
            "intercept": self.intercept,
            "gaze_gain": self.gaze_gain,
            "yaw_gain": self.yaw_gain,
            "left_threshold": self.left_threshold,
            "right_threshold": self.right_threshold,
            "rmse": self.rmse,
            "validation_rmse": self.validation_rmse,
            "sample_count": self.sample_count,
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> GazeCalibration:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("type") != CALIBRATION_TYPE:
            raise ValueError("unsupported gaze calibration profile")
        required_fields = {
            "intercept", "gaze_gain", "yaw_gain", "left_threshold",
            "right_threshold", "rmse", "validation_rmse", "sample_count",
        }
        if not required_fields.issubset(payload):
            raise ValueError("gaze calibration profile is missing required fields")
        return cls(
            intercept=payload["intercept"],
            gaze_gain=payload["gaze_gain"],
            yaw_gain=payload["yaw_gain"],
            left_threshold=payload["left_threshold"],
            right_threshold=payload["right_threshold"],
            rmse=payload["rmse"],
            validation_rmse=payload["validation_rmse"],
            sample_count=payload["sample_count"],
        )


def _fit_linear_model(samples: Sequence[CalibrationSample]) -> tuple[float, float, float]:
    normal = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for sample in samples:
        features = (1.0, sample.raw_gaze_x, sample.yaw_degrees / 30.0)
        for row in range(3):
            rhs[row] += features[row] * sample.target_x
            for column in range(3):
                normal[row][column] += features[row] * features[column]
    return _solve_3x3(normal, rhs)


def _predict_target(
    sample: CalibrationSample, coefficients: tuple[float, float, float]
) -> float:
    intercept, gaze_gain, scaled_yaw_gain = coefficients
    return (
        intercept
        + gaze_gain * sample.raw_gaze_x
        + scaled_yaw_gain * (sample.yaw_degrees / 30.0)
    )


def _root_mean_square_error(
    samples: Sequence[CalibrationSample], coefficients: tuple[float, float, float]
) -> float:
    squared_error = sum(
        (_predict_target(sample, coefficients) - sample.target_x) ** 2
        for sample in samples
    )
    return math.sqrt(squared_error / len(samples))


def _solve_3x3(matrix: list[list[float]], vector: list[float]) -> tuple[float, float, float]:
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-10:
            raise ValueError(
                "calibration samples do not cover enough gaze and head-pose variation"
            )
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(3):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return tuple(augmented[row][3] for row in range(3))


def fit_calibration_csv(csv_path: str | Path) -> GazeCalibration:
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"target_x", "raw_gaze_x", "yaw_degrees"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError("calibration CSV must include target_x, raw_gaze_x, yaw_degrees")
        samples = [
            CalibrationSample(
                target_x=float(row["target_x"]),
                raw_gaze_x=float(row["raw_gaze_x"]),
                yaw_degrees=float(row["yaw_degrees"]),
            )
            for row in reader
        ]
    return GazeCalibration.fit(samples)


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


def run_camera(
    camera_index: int = 0,
    log_file: str | Path = "gaze_3d_benchmark_log.csv",
    calibration: GazeCalibration | None = None,
    calibration_samples_file: str | Path | None = None,
) -> None:
    """Run a local observation demo; optional calibration records metrics, never video."""
    if (
        calibration_samples_file is not None
        and Path(calibration_samples_file).resolve() == Path(log_file).resolve()
    ):
        raise ValueError("calibration samples and benchmark log must use different files")

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open camera {camera_index}")

    dwell_filter = GazeDwellFilter()
    try:
        with ExitStack() as stack:
            face_mesh = stack.enter_context(
                mp.solutions.face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.75,
                    min_tracking_confidence=0.75,
                )
            )
            csv_file = stack.enter_context(open(log_file, "w", newline="", encoding="utf-8"))
            writer = csv.writer(csv_file)
            writer.writerow(
                ("timestamp", "latency_ms", "head_yaw_deg", "head_pitch_deg",
                 "raw_gaze_x", "compensated_gaze_x", "avg_ear", "gaze")
            )
            calibration_writer = None
            if calibration_samples_file is not None:
                sample_path = Path(calibration_samples_file)
                sample_exists = sample_path.exists() and sample_path.stat().st_size > 0
                sample_file = stack.enter_context(
                    open(sample_path, "a", newline="", encoding="utf-8")
                )
                calibration_writer = csv.writer(sample_file)
                if not sample_exists:
                    calibration_writer.writerow(("target_x", "raw_gaze_x", "yaw_degrees"))
            print("Observation-only gaze demo. Press 'q' to quit.")
            if calibration_writer:
                print("Calibration samples: look left/center/right, press 1/2/3; vary head pose.")
            last_sample_time = float("-inf")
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
                    if calibration:
                        compensated_x = calibration.apply(raw_x, yaw)
                        gaze = classify_gaze(
                            compensated_x,
                            ear,
                            left_threshold=calibration.left_threshold,
                            right_threshold=calibration.right_threshold,
                        )
                    else:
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
                if calibration_writer:
                    cv2.putText(
                        frame, "Calibration: look L/C/R then press 1/2/3 (q quits)",
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2,
                    )
                cv2.imshow("EdgeAssist Head-Pose-Compensated Gaze (Observation Only)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if (
                    calibration_writer
                    and key in CALIBRATION_TARGETS
                    and now - last_sample_time >= 0.35
                ):
                    if result.multi_face_landmarks:
                        calibration_writer.writerow(
                            (CALIBRATION_TARGETS[key], round(raw_x, 6), round(yaw, 3))
                        )
                        sample_file.flush()
                        last_sample_time = now
                        print(f"Recorded calibration target {CALIBRATION_TARGETS[key]:.1f}")
                    else:
                        print("No face detected; calibration sample skipped.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Observation-only gaze tracking and calibration")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--log-file", default="gaze_3d_benchmark_log.csv")
    parser.add_argument("--calibration-profile")
    parser.add_argument("--record-calibration")
    parser.add_argument("--fit-calibration-csv")
    args = parser.parse_args()

    if args.fit_calibration_csv:
        if not args.calibration_profile:
            parser.error("--fit-calibration-csv requires --calibration-profile as the output path")
        calibration = fit_calibration_csv(args.fit_calibration_csv)
        calibration.save(args.calibration_profile)
        print(
            f"Saved {calibration.sample_count} calibration samples "
            f"(fit RMSE {calibration.rmse:.4f}, leave-one-out RMSE "
            f"{calibration.validation_rmse:.4f}) to {args.calibration_profile}"
        )
        return

    calibration = (
        GazeCalibration.load(args.calibration_profile) if args.calibration_profile else None
    )
    run_camera(
        camera_index=args.camera,
        log_file=args.log_file,
        calibration=calibration,
        calibration_samples_file=args.record_calibration,
    )


if __name__ == "__main__":
    main()
