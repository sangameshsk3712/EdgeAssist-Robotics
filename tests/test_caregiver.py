import unittest
from types import SimpleNamespace

from edgeassist.caregiver import (
    CaregiverDetector,
    PersonBox,
    select_person_detection,
)


class CaregiverDetectorTests(unittest.TestCase):
    def test_selects_highest_confidence_person_and_normalizes_coordinates(self):
        result = select_person_detection(
            (
                PersonBox("person", 0.7, (10, 20, 50, 100)),
                PersonBox("person", 0.9, (50, 20, 90, 100)),
                PersonBox("chair", 0.99, (0, 0, 100, 100)),
            ),
            image_width=100,
            image_height=200,
            confidence_threshold=0.5,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.center, (0.7, 0.3))
        self.assertEqual(result.bbox, (0.5, 0.1, 0.9, 0.5))
        self.assertEqual(result.confidence, 0.9)

    def test_ignores_low_confidence_and_non_person_detections(self):
        result = select_person_detection(
            (PersonBox("person", 0.4, (10, 10, 50, 50)),),
            image_width=100,
            image_height=100,
        )
        self.assertIsNone(result)

    def test_clips_boxes_to_image_bounds(self):
        result = select_person_detection(
            (PersonBox("person", 0.8, (-10, -20, 50, 100)),),
            image_width=100,
            image_height=100,
        )
        self.assertEqual(result.center, (0.25, 0.5))
        self.assertEqual(result.bbox, (0.0, 0.0, 0.5, 1.0))

    def test_detector_adapts_ultralytics_result_without_loading_model(self):
        box = SimpleNamespace(
            cls=[0],
            conf=[0.87],
            xyxy=[SimpleNamespace(tolist=lambda: [10, 20, 50, 100])],
        )
        model = SimpleNamespace(
            names={0: "person", 1: "bicycle"},
            predict=lambda **kwargs: [SimpleNamespace(boxes=[box])],
        )
        detector = CaregiverDetector(model=model)
        result = detector.detect(SimpleNamespace(shape=(200, 100, 3)))
        self.assertEqual(result.center, (0.3, 0.3))
        self.assertEqual(result.confidence, 0.87)


if __name__ == "__main__":
    unittest.main()
