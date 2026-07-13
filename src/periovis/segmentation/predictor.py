from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class MaskPrediction:
    mask: np.ndarray
    confidence: float


class ToothSegmentationPredictor:
    def __init__(
        self,
        weights_path: Path,
        *,
        device: str = "cpu",
        image_size: int = 640,
        confidence: float = 0.15,
        iou: float = 0.70,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.device = device
        self.image_size = image_size
        self.confidence = confidence
        self.iou = iou
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights_path))
        return self._model

    def predict(self, image_path: Path) -> list[MaskPrediction]:
        image_path = Path(image_path)
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"unable to read image: {image_path}")
        height, width = image.shape[:2]
        model = self._load_model()
        results = model.predict(
            source=str(image_path),
            save=False,
            verbose=False,
            device=self.device,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            retina_masks=True,
        )
        if not results:
            return []
        result = results[0]
        if result.masks is None or result.boxes is None or len(result.boxes) == 0:
            return []
        masks = result.masks.data.detach().cpu().numpy()
        confidences = result.boxes.conf.detach().cpu().numpy()
        predictions: list[MaskPrediction] = []
        for mask, score in zip(masks, confidences, strict=True):
            if mask.shape != (height, width):
                raise ValueError(
                    "retina mask shape does not match original image: "
                    f"{mask.shape} != {(height, width)}"
                )
            predictions.append(
                MaskPrediction(
                    mask=mask.astype(np.float32) > 0.5, confidence=float(score)
                )
            )
        return predictions
