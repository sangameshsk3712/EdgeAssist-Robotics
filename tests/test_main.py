import csv
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from edgeassist.caregiver import PersonDetection
from edgeassist.main import observation_from_detections, run_bench


class UnifiedObservationTests(unittest.TestCase):
    def test_combines_person_and_gaze_without_commands(self):
        observation = observation_from_detections(
            1_000,
            PersonDetection(center=(0.25, 0.6), bbox=(0.1, 0.2, 0.4, 0.8), confidence=0.9),
            "left",
        )
        self.assertTrue(observation.caregiver_present)
        self.assertEqual(observation.caregiver_center, (0.25, 0.6))
        self.assertEqual(observation.gaze, "left")
        self.assertNotIn("command", observation.to_json().decode())

    def test_reports_absence_with_unknown_gaze(self):
        observation = observation_from_detections(1_000, None, "unknown")
        self.assertFalse(observation.caregiver_present)
        self.assertIsNone(observation.caregiver_center)
        self.assertEqual(observation.gaze, "unknown")

    def test_bench_sends_combined_observation_and_logs_frame_metrics(self):
        frame = SimpleNamespace(shape=(20, 30, 3))
        camera = SimpleNamespace(
            isOpened=lambda: True,
            read=lambda: (True, frame),
            release=lambda: None,
        )

        class FakeFaceMesh:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def process(self, _frame):
                return SimpleNamespace(multi_face_landmarks=None)

        face_mesh = FakeFaceMesh()
        cv2 = SimpleNamespace(
            VideoCapture=lambda _index: camera,
            flip=lambda value, _mode: value,
            cvtColor=lambda value, _mode: value,
            COLOR_BGR2RGB=1,
            putText=lambda *args: None,
            FONT_HERSHEY_SIMPLEX=0,
            imshow=lambda *_args: None,
            waitKey=lambda _delay: ord("q"),
            destroyAllWindows=lambda: None,
        )
        mediapipe = SimpleNamespace(
            solutions=SimpleNamespace(
                face_mesh=SimpleNamespace(FaceMesh=lambda **_kwargs: face_mesh)
            )
        )

        with TemporaryDirectory() as directory:
            log_file = Path(directory) / "bench.csv"
            with (
                patch.dict("sys.modules", {"cv2": cv2, "mediapipe": mediapipe}),
                patch("edgeassist.main.CaregiverDetector") as detector_factory,
                patch("edgeassist.main.send_loopback") as send,
            ):
                detector_factory.return_value.detect.return_value = None
                with redirect_stdout(io.StringIO()):
                    run_bench(log_file=log_file)

            observation = send.call_args.args[0]
            self.assertFalse(observation.caregiver_present)
            self.assertEqual(observation.gaze, "unknown")
            self.assertEqual(send.call_args.kwargs, {"port": 5050})
            with log_file.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["gaze"], "unknown")
            self.assertTrue(float(rows[0]["fps"]) > 0.0)


if __name__ == "__main__":
    unittest.main()
