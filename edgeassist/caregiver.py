"""Observation-only YOLO person detection."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Protocol, Sequence


class ImageFrame(Protocol):
    shape: tuple[int, int, int]


class TensorLike(Protocol):
    def __getitem__(self, index: int) -> TensorLike: ...

    def __int__(self) -> int: ...

    def __float__(self) -> float: ...

    def tolist(self) -> list[float]: ...


class YOLOBox(Protocol):
    cls: TensorLike
    conf: TensorLike
    xyxy: TensorLike


class YOLOResult(Protocol):
    boxes: Iterable[YOLOBox]


class YOLOModel(Protocol):
    names: Mapping[int, str] | Mapping[str, str] | Sequence[str]

    def predict(
        self, *, source: ImageFrame, conf: float, verbose: bool
    ) -> Sequence[YOLOResult]: ...


@dataclass(frozen=True)
class PersonBox:
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and normalized between 0 and 1")
        if not all(math.isfinite(value) for value in self.xyxy):
            raise ValueError("box coordinates must be finite")
        x1, y1, x2, y2 = self.xyxy
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box coordinates must form a non-empty rectangle")


@dataclass(frozen=True)
class PersonDetection:
    center: tuple[float, float]
    bbox: tuple[float, float, float, float]
    confidence: float


def select_person_detection(
    candidates: Iterable[PersonBox],
    image_width: int,
    image_height: int,
    confidence_threshold: float = 0.5,
) -> PersonDetection | None:
    """Select the highest-confidence person and return normalized image coordinates."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")

    person = max(
        (
            candidate
            for candidate in candidates
            if candidate.class_name == "person"
            and candidate.confidence >= confidence_threshold
        ),
        key=lambda candidate: candidate.confidence,
        default=None,
    )
    if person is None:
        return None

    x1, y1, x2, y2 = person.xyxy
    x1 = min(image_width, max(0.0, x1))
    y1 = min(image_height, max(0.0, y1))
    x2 = min(image_width, max(0.0, x2))
    y2 = min(image_height, max(0.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None

    bbox = (
        x1 / image_width,
        y1 / image_height,
        x2 / image_width,
        y2 / image_height,
    )
    return PersonDetection(
        center=((x1 + x2) / (2.0 * image_width), (y1 + y2) / (2.0 * image_height)),
        bbox=bbox,
        confidence=person.confidence,
    )


class CaregiverDetector:
    """Detect people with YOLO; person detection does not verify caregiver identity."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        *,
        model: YOLOModel | None = None,
    ) -> None:
        if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if model is None:
            from ultralytics import YOLO

            model = YOLO(model_path)
        self._model = model
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: ImageFrame) -> PersonDetection | None:
        height, width = frame.shape[:2]
        results = self._model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
        )
        if not results:
            return None

        names = self._model.names
        candidates: list[PersonBox] = []
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            if isinstance(names, dict):
                class_name = names.get(class_id, names.get(str(class_id), ""))
            elif isinstance(names, Sequence):
                class_name = names[class_id] if 0 <= class_id < len(names) else ""
            else:
                raise ValueError("YOLO model class names must be a sequence or mapping")
            if class_name != "person":
                continue
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            candidates.append(
                PersonBox(
                    class_name=class_name,
                    confidence=float(box.conf[0]),
                    xyxy=(x1, y1, x2, y2),
                )
            )
        return select_person_detection(
            candidates,
            image_width=width,
            image_height=height,
            confidence_threshold=self.confidence_threshold,
        )
