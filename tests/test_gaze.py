import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from edgeassist.gaze import (
    CalibrationSample,
    GazeDwellFilter,
    GazeCalibration,
    classify_gaze,
    compensate_gaze_x,
    compute_binocular_metrics,
    fit_calibration_csv,
    run_camera,
)


def landmarks_for_eyes(iris_x):
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    specs = (
        (468, 33, 133, 160, 144, 158, 153),
        (473, 362, 263, 387, 373, 385, 380),
    )
    for iris, corner_a, corner_b, v1a, v1b, v2a, v2b in specs:
        points[corner_a] = SimpleNamespace(x=0.2, y=0.5)
        points[corner_b] = SimpleNamespace(x=0.8, y=0.5)
        points[iris] = SimpleNamespace(x=iris_x, y=0.5)
        points[v1a] = SimpleNamespace(x=0.4, y=0.4)
        points[v1b] = SimpleNamespace(x=0.4, y=0.6)
        points[v2a] = SimpleNamespace(x=0.6, y=0.4)
        points[v2b] = SimpleNamespace(x=0.6, y=0.6)
    return points


class GazeTests(unittest.TestCase):
    def test_binocular_ratios_share_image_direction(self):
        gaze_x, ear = compute_binocular_metrics(landmarks_for_eyes(0.68))
        self.assertAlmostEqual(gaze_x, 0.8)
        self.assertAlmostEqual(ear, 1 / 3)

    def test_yaw_compensation_is_clamped(self):
        self.assertAlmostEqual(compensate_gaze_x(0.5, 10.0), 0.455)
        self.assertEqual(compensate_gaze_x(0.01, 100.0), 0.0)

    def test_closed_eyes_are_unknown_not_a_command(self):
        self.assertEqual(classify_gaze(0.2, 0.1), "unknown")
        self.assertEqual(classify_gaze(0.2, 0.3), "left")
        self.assertEqual(classify_gaze(0.8, 0.3), "right")

    def test_dwell_and_unknown_face_handling(self):
        tracker = GazeDwellFilter(dwell_seconds=0.3)
        self.assertEqual(tracker.update("left", 1.0), "unknown")
        self.assertEqual(tracker.update("left", 1.31), "left")
        self.assertEqual(tracker.update("unknown", 1.32), "unknown")

    def test_zero_dwell_confirms_immediately(self):
        tracker = GazeDwellFilter(dwell_seconds=0)
        self.assertEqual(tracker.update("center", 1.0), "center")

    def test_fits_profile_from_varied_target_and_head_pose_samples(self):
        samples = []
        for target_x in (0.2, 0.5, 0.8):
            for yaw in (-15.0, 0.0, 15.0):
                raw_x = (target_x - 0.1 + 0.002 * yaw) / 0.8
                samples.append(CalibrationSample(target_x, raw_x, yaw))

        profile = GazeCalibration.fit(samples)
        self.assertAlmostEqual(profile.intercept, 0.1)
        self.assertAlmostEqual(profile.gaze_gain, 0.8)
        self.assertAlmostEqual(profile.yaw_gain, -0.002)
        self.assertAlmostEqual(profile.left_threshold, 0.35)
        self.assertAlmostEqual(profile.right_threshold, 0.65)
        self.assertLess(profile.rmse, 1e-8)
        self.assertLess(profile.validation_rmse, 1e-8)
        self.assertAlmostEqual(profile.apply(samples[0].raw_gaze_x, samples[0].yaw_degrees), 0.2)

    def test_validation_error_exposes_a_calibration_outlier(self):
        samples = []
        for target_x in (0.2, 0.5, 0.8):
            for yaw in (-15.0, 0.0, 15.0):
                raw_x = (target_x - 0.1 + 0.002 * yaw) / 0.8
                if target_x == 0.5 and yaw == 0.0:
                    raw_x += 0.08
                samples.append(CalibrationSample(target_x, raw_x, yaw))

        profile = GazeCalibration.fit(samples)
        self.assertGreater(profile.validation_rmse, profile.rmse)

    def test_rejects_calibration_without_head_pose_variation(self):
        samples = [
            CalibrationSample(target_x, raw_x, 0.0)
            for target_x, raw_values in (
                (0.2, (0.19, 0.2, 0.21)),
                (0.5, (0.49, 0.5, 0.51)),
                (0.8, (0.79, 0.8, 0.81)),
            )
            for raw_x in raw_values
        ]
        with self.assertRaisesRegex(ValueError, "variation"):
            GazeCalibration.fit(samples)

    def test_profile_round_trip_and_csv_fit(self):
        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / "samples.csv"
            profile_path = Path(directory) / "profile.json"
            csv_path.write_text(
                "target_x,raw_gaze_x,yaw_degrees\n"
                + "".join(
                    f"{target},{(target - 0.1 + 0.002 * yaw) / 0.8},{yaw}\n"
                    for target in (0.2, 0.5, 0.8)
                    for yaw in (-15, 0, 15)
                ),
                encoding="utf-8",
            )
            profile = fit_calibration_csv(csv_path)
            profile.save(profile_path)
            self.assertEqual(GazeCalibration.load(profile_path), profile)

    def test_camera_rejects_colliding_sample_and_log_paths(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "measurements.csv"
            with self.assertRaisesRegex(ValueError, "different files"):
                run_camera(log_file=path, calibration_samples_file=path)


if __name__ == "__main__":
    unittest.main()
