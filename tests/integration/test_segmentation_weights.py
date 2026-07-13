from pathlib import Path

import cv2
import numpy as np

from periovis.segmentation.predictor import ToothSegmentationPredictor


def test_uploaded_segmentation_weights_load_on_cpu(tmp_path: Path, seg_weights: Path) -> None:
    image_path = tmp_path / "blank.png"
    cv2.imwrite(str(image_path), np.zeros((128, 128), dtype=np.uint8))
    predictor = ToothSegmentationPredictor(seg_weights, device="cpu", image_size=128)
    result = predictor.predict(image_path)
    assert isinstance(result, list)
