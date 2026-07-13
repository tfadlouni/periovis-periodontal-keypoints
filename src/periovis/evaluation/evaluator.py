from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from periovis.constants import reported_keypoint_indices
from periovis.data.dataset import DatasetConfig, PeriodontalCropDataset
from periovis.evaluation.metrics import PRCKResult, paper_prck
from periovis.geometry.affine import transform_points
from periovis.models.decoding import decode_dark


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    metrics: dict[str, Any]
    predictions: pd.DataFrame


@dataclass(frozen=True, slots=True)
class _Candidate:
    record: dict[str, Any]
    predicted_original: np.ndarray
    target_original: np.ndarray
    visibility: np.ndarray
    peak_confidence: np.ndarray
    score: float
    anatomical_penalty: float


def _six_indices(class_id: int) -> np.ndarray:
    return np.asarray(reported_keypoint_indices(class_id), dtype=np.int64)


def _anatomical_penalty(points: np.ndarray, visibility: np.ndarray) -> float:
    penalty = 0.0
    side_pairs = ((0, 3), (1, 4), (2, 5))
    signs: list[float] = []
    for left, right in side_pairs:
        if visibility[left] > 0 and visibility[right] > 0:
            difference = float(points[right, 0] - points[left, 0])
            if abs(difference) > 1e-6:
                signs.append(np.sign(difference))
    if signs and not (
        all(sign > 0 for sign in signs) or all(sign < 0 for sign in signs)
    ):
        penalty += 1.0
    for cej_index, root_index in ((0, 2), (3, 5)):
        if visibility[cej_index] > 0 and visibility[root_index] > 0:
            if points[root_index, 1] <= points[cej_index, 1]:
                penalty += 1.0
    if visibility[6] > 0 and visibility[[0, 3]].max() > 0:
        visible_cej = [index for index in (0, 3) if visibility[index] > 0]
        if points[6, 1] <= points[visible_cej, 1].mean():
            penalty += 1.0
    return penalty


class Evaluator:
    def __init__(
        self,
        *,
        model: nn.Module,
        dataset_config: DatasetConfig,
        device: torch.device,
        include_failures: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.dataset_config = dataset_config
        self.device = device
        self.include_failures = include_failures

    def _load_checkpoint(self, checkpoint: Path | None) -> None:
        if checkpoint is None:
            return
        payload = torch.load(
            Path(checkpoint), map_location=self.device, weights_only=False
        )
        state = payload.get("model", payload)
        self.model.load_state_dict(state)

    @torch.no_grad()
    def _predict_candidate(self, record: dict[str, Any]) -> _Candidate:
        dataset = PeriodontalCropDataset([record], self.dataset_config, training=False)
        sample = dataset[0]
        image = sample["image"].unsqueeze(0).to(self.device)
        self.model.eval()
        heatmaps = self.model(image)
        decoded = decode_dark(heatmaps)[0].detach().cpu().numpy()
        decoded *= self.dataset_config.input_size / heatmaps.shape[-1]
        inverse = np.asarray(record["inverse"], dtype=np.float64)
        predicted_original = transform_points(decoded, inverse)
        target_original = sample["keypoints_original"].numpy()
        visibility = sample["visibility"].numpy()
        peaks = (
            heatmaps.reshape(1, heatmaps.shape[1], -1)
            .amax(dim=-1)[0]
            .detach()
            .cpu()
            .numpy()
        )
        penalty = _anatomical_penalty(decoded, visibility)
        visible = visibility > 0
        mean_confidence = float(peaks[visible].mean()) if np.any(visible) else 0.0
        score = mean_confidence - 0.25 * penalty
        return _Candidate(
            record=record,
            predicted_original=predicted_original,
            target_original=target_original,
            visibility=visibility,
            peak_confidence=peaks,
            score=score,
            anatomical_penalty=penalty,
        )

    def evaluate(
        self,
        records: Sequence[dict[str, Any]],
        checkpoint: Path | None = None,
        *,
        mode: Literal["A", "B"] = "A",
    ) -> EvaluationReport:
        self._load_checkpoint(checkpoint)
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            key = (
                str(record.get("source_image", "unknown")),
                int(record.get("tooth_index", -1)),
            )
            grouped[key].append(dict(record))

        tooth_results: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        for (source_image, tooth_index), tooth_records in sorted(grouped.items()):
            candidates: list[_Candidate] = []
            for record in tooth_records if mode == "B" else tooth_records[:1]:
                if record.get("status") == "ok" and record.get("crop_path"):
                    try:
                        candidates.append(self._predict_candidate(record))
                    except Exception as exc:
                        record["evaluation_error"] = str(exc)
            selected = (
                max(candidates, key=lambda candidate: candidate.score)
                if candidates
                else None
            )
            reference = selected.record if selected is not None else tooth_records[0]
            class_id = int(reference.get("class_id", -1))
            indices = _six_indices(class_id)
            visibility7 = np.asarray(reference.get("visibility", [0] * 7), dtype=float)
            inverse = np.asarray(reference.get("inverse", np.eye(3)), dtype=float)
            target_crop = np.asarray(
                reference.get("transformed_keypoints", np.zeros((7, 2))), dtype=float
            )
            target_original7 = (
                selected.target_original
                if selected is not None
                else transform_points(target_crop, inverse)
            )
            target6 = target_original7[indices]
            visibility6 = visibility7[indices]
            if selected is None:
                predicted6 = np.full((6, 2), np.inf, dtype=float)
                status = str(reference.get("status", "evaluation_failed"))
                selected_polarity = None
                selected_score = None
                alternate_scores: list[float] = []
            else:
                predicted6 = selected.predicted_original[indices]
                status = "ok"
                selected_polarity = selected.record.get("polarity")
                selected_score = selected.score
                alternate_scores = [candidate.score for candidate in candidates]
            box = np.asarray(
                reference.get("image_box_xywh_original", [0, 0, 1, 1]), dtype=float
            )
            tooth_results.append(
                {
                    "source_image": source_image,
                    "tooth_index": tooth_index,
                    "predicted": predicted6,
                    "target": target6,
                    "visibility": visibility6,
                    "box": box,
                    "status": status,
                    "rotation_target_deg": reference.get("rotation_target_deg"),
                    "rotation_pred_deg": reference.get("rotation_pred_deg"),
                }
            )
            for landmark_index in range(6):
                prediction = predicted6[landmark_index]
                finite = bool(np.isfinite(prediction).all())
                rows.append(
                    {
                        "source_image": source_image,
                        "tooth_index": tooth_index,
                        "class_id": class_id,
                        "landmark_index": landmark_index,
                        "source_keypoint_index": int(indices[landmark_index]),
                        "target_x": float(target6[landmark_index, 0]),
                        "target_y": float(target6[landmark_index, 1]),
                        "pred_x": float(prediction[0]) if finite else None,
                        "pred_y": float(prediction[1]) if finite else None,
                        "visibility": float(visibility6[landmark_index]),
                        "status": status,
                        "selected_polarity": selected_polarity,
                        "selected_score": selected_score,
                        "candidate_scores": alternate_scores,
                    }
                )

        by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in tooth_results:
            by_image[result["source_image"]].append(result)
        full_predictions: list[np.ndarray] = []
        full_targets: list[np.ndarray] = []
        full_boxes: list[np.ndarray] = []
        full_visibility: list[np.ndarray] = []
        matched_predictions: list[np.ndarray] = []
        matched_targets: list[np.ndarray] = []
        matched_boxes: list[np.ndarray] = []
        matched_visibility: list[np.ndarray] = []
        matched_normalization_boxes: list[np.ndarray] = []
        pixel_errors: list[float] = []
        normalized_errors_matched: list[float] = []
        normalized_errors_full: list[float] = []
        rotation_errors: list[float] = []
        expected_visible = 0
        predicted_visible = 0
        for image_results in by_image.values():
            image_box_array = np.stack([item["box"] for item in image_results])
            image_diag = float(
                np.hypot(image_box_array[:, 2].mean(), image_box_array[:, 3].mean())
            )
            full_predictions.append(
                np.stack([item["predicted"] for item in image_results])
            )
            full_targets.append(np.stack([item["target"] for item in image_results]))
            full_boxes.append(image_box_array)
            full_visibility.append(
                np.stack([item["visibility"] for item in image_results])
            )
            matched = [item for item in image_results if item["status"] == "ok"]
            if matched:
                matched_predictions.append(
                    np.stack([item["predicted"] for item in matched])
                )
                matched_targets.append(np.stack([item["target"] for item in matched]))
                matched_boxes.append(np.stack([item["box"] for item in matched]))
                matched_visibility.append(
                    np.stack([item["visibility"] for item in matched])
                )
                matched_normalization_boxes.append(image_box_array)
            for item in image_results:
                if (
                    item.get("rotation_target_deg") is not None
                    and item.get("rotation_pred_deg") is not None
                ):
                    delta = (
                        float(item["rotation_pred_deg"])
                        - float(item["rotation_target_deg"])
                        + 90.0
                    ) % 180.0 - 90.0
                    rotation_errors.append(abs(delta))
                valid = item["visibility"] > 0
                expected_visible += int(valid.sum())
                if item["status"] == "ok":
                    predicted_visible += int(valid.sum())
                    errors = np.linalg.norm(item["predicted"] - item["target"], axis=1)[
                        valid
                    ]
                    pixel_errors.extend(errors.tolist())
                    if image_diag > 0:
                        normalized = (errors / image_diag).tolist()
                        normalized_errors_matched.extend(normalized)
                        normalized_errors_full.extend(normalized)
                elif self.include_failures:
                    normalized_errors_full.extend([1.0] * int(valid.sum()))
        full_result = (
            paper_prck(
                full_predictions,
                full_targets,
                full_boxes,
                full_visibility,
                threshold=0.05,
            )
            if full_predictions
            else PRCKResult(np.zeros(6, dtype=int), np.zeros(6, dtype=int))
        )
        matched_result = (
            paper_prck(
                matched_predictions,
                matched_targets,
                matched_boxes,
                matched_visibility,
                threshold=0.05,
                normalization_boxes=matched_normalization_boxes,
            )
            if matched_predictions
            else PRCKResult(np.zeros(6, dtype=int), np.zeros(6, dtype=int))
        )
        metrics = {
            "coverage": (
                predicted_visible / expected_visible if expected_visible else 0.0
            ),
            "expected_visible_landmarks": expected_visible,
            "predicted_visible_landmarks": predicted_visible,
            "prck005_overall_full_coverage": full_result.overall,
            "prck005_per_landmark_full_coverage": full_result.per_keypoint.tolist(),
            "prck005_overall_matched_only": matched_result.overall,
            "prck005_per_landmark_matched_only": matched_result.per_keypoint.tolist(),
            "prck005_numerator": full_result.numerator.tolist(),
            "prck005_denominator": full_result.denominator.tolist(),
            "pixel_error_mean": float(np.mean(pixel_errors)) if pixel_errors else None,
            "pixel_error_median": (
                float(np.median(pixel_errors)) if pixel_errors else None
            ),
            "pixel_error_p95": (
                float(np.percentile(pixel_errors, 95)) if pixel_errors else None
            ),
            "nme_matched_only": (
                float(np.mean(normalized_errors_matched))
                if normalized_errors_matched
                else None
            ),
            "nme_full_coverage": (
                float(np.mean(normalized_errors_full))
                if normalized_errors_full
                else None
            ),
            "rotation_error_mean_deg": (
                float(np.mean(rotation_errors)) if rotation_errors else None
            ),
        }
        return EvaluationReport(metrics=metrics, predictions=pd.DataFrame(rows))
