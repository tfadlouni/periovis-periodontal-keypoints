from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from periovis.segmentation.predictor import ToothSegmentationPredictor


class _FakeModel:
    def __init__(self) -> None:
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        mask = torch.zeros((1, 20, 30), dtype=torch.float32)
        mask[:, 5:15, 8:22] = 1
        result = SimpleNamespace(
            masks=SimpleNamespace(data=mask),
            boxes=SimpleNamespace(conf=torch.tensor([0.9]), __len__=lambda self: 1),
        )

        # SimpleNamespace cannot customize len, so use a tiny wrapper for boxes.
        class Boxes:
            conf = torch.tensor([0.9])

            def __len__(self):
                return 1

        result.boxes = Boxes()
        return [result]


def test_predict_requests_retina_masks_and_preserves_original_shape(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "image.png"
    cv2.imwrite(str(image_path), np.zeros((20, 30), dtype=np.uint8))
    model = _FakeModel()
    predictor = ToothSegmentationPredictor(Path("weights.pt"), device="cpu")
    predictor._model = model

    predictions = predictor.predict(image_path)

    assert model.kwargs["retina_masks"] is True
    assert predictions[0].mask.shape == (20, 30)
    assert predictions[0].mask.dtype == np.bool_
