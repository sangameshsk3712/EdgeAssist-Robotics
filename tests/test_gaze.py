import unittest
from types import SimpleNamespace

from edgeassist.gaze import (
    GazeDwellFilter,
    classify_gaze,
    compensate_gaze_x,
    compute_binocular_metrics,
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


if __name__ == "__main__":
    unittest.main()
