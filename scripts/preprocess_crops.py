from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

from periovis.config import load_config
from periovis.constants import TOOTH_CLASSES
from periovis.data.labels import parse_rotation_label, parse_standard_label
from periovis.data.schemas import RotationAnnotation, ToothAnnotation
from periovis.geometry.crops import (
    CropRecord,
    build_polarity_variants,
    select_roots_down,
)
from periovis.geometry.orientation import (
    corrective_rotation_to_vertical_deg,
    estimate_axis_deg,
    wrap_axis_deg,
)
from periovis.segmentation.matching import (
    MaskMatch,
    MatchingConfig,
    match_masks_to_boxes,
)
from periovis.segmentation.predictor import ToothSegmentationPredictor
from periovis.visualization.qc import save_crop_qc


def _bbox_to_pixels(
    bbox: np.ndarray, width: int, height: int
) -> tuple[float, float, float, float]:
    cx, cy, bw, bh = bbox.astype(float)
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return x1, y1, x2, y2


def _box_xywh(box_xyxy: np.ndarray) -> list[float]:
    x1, y1, x2, y2 = map(float, box_xyxy)
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]


def _pair_tooth_annotations(
    annotations: Sequence[ToothAnnotation], rotations: Sequence[RotationAnnotation]
) -> list[tuple[ToothAnnotation, RotationAnnotation]]:
    if len(annotations) != len(rotations):
        raise ValueError(
            "standard/rotation annotation count mismatch: "
            f"{len(annotations)} != {len(rotations)}"
        )
    pairs: list[tuple[ToothAnnotation, RotationAnnotation]] = []
    for index, (annotation, rotation) in enumerate(
        zip(annotations, rotations, strict=True)
    ):
        if annotation.class_id != rotation.class_id:
            raise ValueError(
                "standard/rotation class mismatch at row "
                f"{index + 1}: {annotation.class_id} != {rotation.class_id}"
            )
        if annotation.class_id in TOOTH_CLASSES:
            pairs.append((annotation, rotation))
    return pairs


def _record_json(
    record: CropRecord,
    *,
    source_image: Path,
    mask_status: str,
    class_id: int,
    box_xyxy: np.ndarray,
    rotation_target_deg: float | None,
    rotation_pred_deg: float | None,
    match: MaskMatch | None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "source_image": str(source_image.resolve()),
        "tooth_index": record.tooth_index,
        "class_id": int(class_id),
        "image_box_xywh_original": _box_xywh(box_xyxy),
        "status": record.status,
        "mask_status": mask_status,
        "angle_deg": record.angle_deg,
        "rotation_target_deg": rotation_target_deg,
        "rotation_pred_deg": rotation_pred_deg,
        "matrix": record.matrix.tolist(),
        "inverse": record.inverse.tolist(),
        "transformed_keypoints": record.transformed_keypoints.tolist(),
        "visibility": record.visibility.tolist(),
        "crop_path": record.crop_path,
        "expanded_box_xyxy": list(record.expanded_box_xyxy),
        "offending_landmark_indices": list(record.offending_landmark_indices),
        "polarity": record.polarity,
    }
    if match is not None:
        payload.update(
            {
                "mask_top_score": match.top_score,
                "mask_second_score": match.second_score,
                "mask_box_iou": match.mask_box_iou,
                "mask_overlap_fraction": match.overlap_fraction,
                "mask_centroid_containment": match.centroid_containment,
                "mask_normalized_centroid_distance": match.normalized_centroid_distance,
            }
        )
    return payload


def _failure_record(
    *,
    source_image: Path,
    tooth_index: int,
    annotation: ToothAnnotation,
    rotation: RotationAnnotation,
    box_xyxy: np.ndarray,
    image_width: int,
    image_height: int,
    status: str,
    reason: str,
    match: MaskMatch | None = None,
) -> dict[str, object]:
    keypoints = annotation.keypoints[:7, :2].astype(np.float64, copy=True)
    keypoints[:, 0] *= image_width
    keypoints[:, 1] *= image_height
    payload: dict[str, object] = {
        "source_image": str(source_image.resolve()),
        "tooth_index": int(tooth_index),
        "class_id": int(annotation.class_id),
        "image_box_xywh_original": _box_xywh(box_xyxy),
        "status": status,
        "mask_status": status,
        "reason": reason,
        "angle_deg": None,
        "rotation_target_deg": rotation.angle_degrees,
        "rotation_pred_deg": None,
        "matrix": np.eye(3, dtype=float).tolist(),
        "inverse": np.eye(3, dtype=float).tolist(),
        "transformed_keypoints": keypoints.tolist(),
        "visibility": annotation.keypoints[:7, 2].astype(float).tolist(),
        "crop_path": "",
        "expanded_box_xyxy": list(map(float, box_xyxy)),
        "offending_landmark_indices": [],
        "polarity": None,
    }
    if match is not None:
        payload.update(
            {
                "mask_top_score": match.top_score,
                "mask_second_score": match.second_score,
                "mask_box_iou": match.mask_box_iou,
                "mask_overlap_fraction": match.overlap_fraction,
                "mask_centroid_containment": match.centroid_containment,
                "mask_normalized_centroid_distance": match.normalized_centroid_distance,
            }
        )
    return payload


def _select_variants(
    variants: tuple[CropRecord, CropRecord],
    *,
    mode: str,
    partition: str,
    split: str,
) -> tuple[CropRecord, ...]:
    if mode == "A" or (partition == "fold" and split == "train"):
        return (select_roots_down(variants),)
    return variants


def _resolve_partition_paths(
    dataset_root: Path,
    *,
    partition: str,
    fold: int | None,
    split: str,
    mode: str,
) -> tuple[Path, Path, Path, str, str]:
    mode_root = Path(f"mode_{mode}")
    if partition == "fold":
        if fold is None:
            raise ValueError("fold is required when partition='fold'")
        fold_name = f"f{fold}"
        image_dir = (
            dataset_root
            / "1_Experiment"
            / "standard_box"
            / fold_name
            / split
            / "images"
        )
        rotation_dir = (
            dataset_root
            / "1_Experiment"
            / "rotating_box"
            / fold_name
            / split
            / "labels"
        )
        return (
            mode_root / fold_name,
            image_dir,
            rotation_dir,
            f"metadata_{split}.jsonl",
            split,
        )
    if partition == "holdout":
        return (
            mode_root / "holdout",
            dataset_root / "1_Experiment" / "holdout_test_standard_box" / "images",
            dataset_root / "1_Experiment" / "holdout_test_rotating_box" / "labels",
            "metadata.jsonl",
            "all",
        )
    if partition == "external":
        return (
            mode_root / "external",
            dataset_root / "3_External_Set" / "standard_box" / "images",
            dataset_root / "3_External_Set" / "rotating_box" / "labels",
            "metadata.jsonl",
            "all",
        )
    raise ValueError(f"unknown partition: {partition}")


def _axis_from_vertical_tilt(tilt_deg: float) -> float:
    """Convert the paper's signed tilt-from-vertical angle to an image-axis angle."""
    return wrap_axis_deg(90.0 + float(tilt_deg))


def _device_arg(value: str) -> str:
    if value != "auto":
        return value
    return "0" if torch.cuda.is_available() else "cpu"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument(
        "--partition", choices=("fold", "holdout", "external"), default="fold"
    )
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--mode", choices=("A", "B"), default="B")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--qc", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        output_relative, image_dir, rotation_dir, metadata_name, crop_suffix = (
            _resolve_partition_paths(
                cfg.dataset_root,
                partition=args.partition,
                fold=args.fold,
                split=args.split,
                mode=args.mode,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))
    label_dir = image_dir.parent / "labels"
    if not image_dir.exists():
        print(f"ERROR: image directory does not exist: {image_dir}")
        return 2

    predictor = (
        ToothSegmentationPredictor(
            cfg.segmentation_weights, device=_device_arg(args.device)
        )
        if args.mode == "B"
        else None
    )
    output_dir = cfg.output_root / "preprocessed" / output_relative
    crop_dir = output_dir / "crops" / crop_suffix
    qc_dir = output_dir / "qc" / crop_suffix
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / metadata_name
    image_paths = sorted(image_dir.glob("*"))
    if args.limit is not None:
        image_paths = image_paths[: args.limit]

    records: list[dict[str, object]] = []
    for image_path in image_paths:
        if not image_path.is_file():
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"unable to read image: {image_path}")
        height, width = image.shape
        standard_path = label_dir / f"{image_path.stem}.txt"
        rotation_path = rotation_dir / f"{image_path.stem}.txt"
        pairs = _pair_tooth_annotations(
            parse_standard_label(standard_path), parse_rotation_label(rotation_path)
        )
        annotations = [annotation for annotation, _ in pairs]
        rotations = [rotation for _, rotation in pairs]
        boxes = np.asarray(
            [
                _bbox_to_pixels(annotation.bbox_xywh, width, height)
                for annotation in annotations
            ],
            dtype=float,
        )
        if not pairs:
            continue

        if args.mode == "A":
            matches: list[MaskMatch | None] = [None] * len(pairs)
            masks: list[object] = [None] * len(pairs)
        else:
            assert predictor is not None
            try:
                predicted_masks = predictor.predict(image_path)
                mask_matches = match_masks_to_boxes(
                    predicted_masks, boxes, MatchingConfig()
                )
                matches = list(mask_matches)
                masks = [
                    (
                        predicted_masks[match.mask_index].mask
                        if match.mask_index is not None
                        else None
                    )
                    for match in mask_matches
                ]
            except Exception as exc:
                for tooth_index, ((annotation, rotation), box) in enumerate(
                    zip(pairs, boxes, strict=True)
                ):
                    records.append(
                        _failure_record(
                            source_image=image_path,
                            tooth_index=tooth_index,
                            annotation=annotation,
                            rotation=rotation,
                            box_xyxy=box,
                            image_width=width,
                            image_height=height,
                            status="segmentation_failed",
                            reason=str(exc),
                        )
                    )
                continue

        for tooth_index, (
            (annotation, rotation),
            box,
            match,
            matched_mask,
        ) in enumerate(zip(pairs, boxes, matches, masks, strict=True)):
            if args.mode == "B" and (match is None or match.mask_index is None):
                records.append(
                    _failure_record(
                        source_image=image_path,
                        tooth_index=tooth_index,
                        annotation=annotation,
                        rotation=rotation,
                        box_xyxy=box,
                        image_width=width,
                        image_height=height,
                        status=match.status if match is not None else "mask_missing",
                        reason="no one-to-one segmentation mask match",
                        match=match,
                    )
                )
                continue

            keypoints = annotation.keypoints[:7, :2].copy()
            keypoints[:, 0] *= width
            keypoints[:, 1] *= height
            visibility = annotation.keypoints[:7, 2].copy()
            if args.mode == "A":
                mask = np.zeros(image.shape, dtype=bool)
                corrective = -float(rotation.angle_degrees or 0.0)
                rotation_pred = rotation.angle_degrees
                mask_status = "ground_truth_rotation"
            else:
                mask = np.asarray(matched_mask, dtype=bool)
                axis = estimate_axis_deg(mask)
                corrective = corrective_rotation_to_vertical_deg(axis)
                rotation_pred = -corrective
                mask_status = match.status if match is not None else "mask_missing"

            all_variants = build_polarity_variants(
                image=image,
                mask=mask,
                tooth_box_xyxy=tuple(box),
                keypoints_xy=keypoints,
                visibility=visibility,
                angle_deg=corrective,
                input_size=cfg.crop.input_size,
                horizontal_margin=cfg.crop.horizontal_margin,
                coronal_margin=cfg.crop.coronal_margin,
                apical_margin=cfg.crop.apical_margin,
                output_dir=crop_dir,
                image_stem=image_path.stem,
                tooth_index=tooth_index,
            )
            variants = _select_variants(
                all_variants,
                mode=args.mode,
                partition=args.partition,
                split=args.split,
            )
            for record in variants:
                records.append(
                    _record_json(
                        record,
                        source_image=image_path,
                        mask_status=mask_status,
                        class_id=annotation.class_id,
                        box_xyxy=box,
                        rotation_target_deg=rotation.angle_degrees,
                        rotation_pred_deg=rotation_pred,
                        match=match,
                    )
                )
                if args.qc and record.status == "ok":
                    save_crop_qc(
                        image=image,
                        mask=mask,
                        tooth_box_xyxy=tuple(box),
                        axis_deg=_axis_from_vertical_tilt(float(rotation_pred or 0.0)),
                        keypoints_xy=keypoints,
                        record=record,
                        output_path=qc_dir
                        / (
                            f"{image_path.stem}_tooth{tooth_index:02d}_"
                            f"{record.polarity}.png"
                        ),
                    )

    with metadata_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    print(f"wrote {len(records)} records to {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
