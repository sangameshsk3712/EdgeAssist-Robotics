"""Unified observation-only bench runner for person detection and gaze."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
import math
from pathlib import Path
import time

from edgeassist.caregiver import CaregiverDetector, PersonDetection
from edgeassist.gaze import (
    Gaze,
    GazeCalibration,
    GazeDwellFilter,
    classify_gaze,
    compensate_gaze_x,
    compute_binocular_metrics,
    estimate_head_pose,
)
from edgeassist.telemetry import Observation, send_loopback


def observation_from_detections(
    timestamp_ms: int,
    person: PersonDetection | None,
    gaze: Gaze,
) -> Observation:
    return Observation(
        timestamp_ms=timestamp_ms,
        caregiver_present=person is not None,
        caregiver_center=person.center if person is not None else None,
        gaze=gaze,
    )


def run_bench(
    *,
    camera_index: int = 0,
    model_path: str = "yolov8n.pt",
    confidence_threshold: float = 0.5,
    log_file: str | Path = "edgeassist_bench_log.csv",
    calibration: GazeCalibration | None = None,
    port: int = 5050,
    telemetry_hz: float = 10.0,
) -> None:
    if not math.isfinite(telemetry_hz) or telemetry_hz <= 0.0:
        raise ValueError("telemetry_hz must be positive and finite")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")

    import cv2
    import mediapipe as mp

    detector = CaregiverDetector(model_path, confidence_threshold)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open camera {camera_index}")

    gaze_filter = GazeDwellFilter()
    send_interval = 1.0 / telemetry_hz
    last_send_time = float("-inf")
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
            log_stream = stack.enter_context(open(log_file, "w", newline="", encoding="utf-8"))
            writer = csv.writer(log_stream)
            writer.writerow(
                (
                    "timestamp_ms",
                    "latency_ms",
                    "fps",
                    "caregiver_present",
                    "caregiver_center_x",
                    "caregiver_center_y",
                    "detection_confidence",
                    "head_yaw_deg",
                    "head_pitch_deg",
                    "raw_gaze_x",
                    "calibrated_gaze_x",
                    "avg_ear",
                    "gaze",
                )
            )
            print("Observation-only bench runner. Press 'q' to quit.")
            print("UDP observations are restricted to 127.0.0.1.")

            while True:
                frame_started = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                person = detector.detect(frame)

                result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                now = time.monotonic()
                yaw = pitch = 0.0
                raw_gaze_x = calibrated_gaze_x = 0.5
                ear = 0.0
                gaze: Gaze = "unknown"

                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    yaw, pitch = estimate_head_pose(landmarks, width, height)
                    raw_gaze_x, ear = compute_binocular_metrics(landmarks)
                    if calibration is None:
                        calibrated_gaze_x = compensate_gaze_x(raw_gaze_x, yaw)
                        gaze = classify_gaze(calibrated_gaze_x, ear)
                    else:
                        calibrated_gaze_x = calibration.apply(raw_gaze_x, yaw)
                        gaze = classify_gaze(
                            calibrated_gaze_x,
                            ear,
                            left_threshold=calibration.left_threshold,
                            right_threshold=calibration.right_threshold,
                        )

                gaze = gaze_filter.update(gaze, now)
                timestamp_ms = time.time_ns() // 1_000_000
                observation = observation_from_detections(timestamp_ms, person, gaze)

                if now - last_send_time >= send_interval:
                    send_loopback(observation, port=port)
                    last_send_time = now

                latency_ms = (time.perf_counter() - frame_started) * 1000.0
                fps = 1000.0 / latency_ms if latency_ms > 0.0 else 0.0
                writer.writerow(
                    (
                        timestamp_ms,
                        round(latency_ms, 2),
                        round(fps, 2),
                        observation.caregiver_present,
                        *(person.center if person is not None else ("", "")),
                        round(person.confidence, 4) if person is not None else "",
                        round(yaw, 2),
                        round(pitch, 2),
                        round(raw_gaze_x, 4),
                        round(calibrated_gaze_x, 4),
                        round(ear, 4),
                        gaze,
                    )
                )

                if person is not None:
                    x1, y1, x2, y2 = person.bbox
                    top_left = (int(x1 * width), int(y1 * height))
                    bottom_right = (int(x2 * width), int(y2 * height))
                    cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"PERSON {person.confidence:.2f}",
                        (top_left[0], max(20, top_left[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
                cv2.putText(
                    frame,
                    f"GAZE: {gaze} | yaw {yaw:+.1f} | {latency_ms:.1f}ms {fps:.1f}FPS",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("EdgeAssist Observation-Only Bench Runner", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local person and gaze observation benchmarks")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--log-file", default="edgeassist_bench_log.csv")
    parser.add_argument("--calibration-profile")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--telemetry-hz", type=float, default=10.0)
    args = parser.parse_args()

    calibration = (
        GazeCalibration.load(args.calibration_profile) if args.calibration_profile else None
    )
    run_bench(
        camera_index=args.camera,
        model_path=args.model,
        confidence_threshold=args.confidence,
        log_file=args.log_file,
        calibration=calibration,
        port=args.port,
        telemetry_hz=args.telemetry_hz,
    )


if __name__ == "__main__":
    main()
