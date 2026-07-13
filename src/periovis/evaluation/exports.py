from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from periovis.evaluation.evaluator import EvaluationReport

_TARGET_COLOR = (0, 255, 0)
_PREDICTION_COLOR = (0, 0, 255)


def _safe_overlay_name(source_image: str) -> str:
    source = Path(source_image)
    digest = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:10]
    return f"{source.stem}_{digest}.png"


def export_qc_overlays(
    report: EvaluationReport, output_dir: Path, *, max_images: int = 20
) -> list[Path]:
    if max_images <= 0 or report.predictions.empty:
        return []
    destination = Path(output_dir) / "qc"
    written: list[Path] = []
    grouped = report.predictions.groupby("source_image", sort=True)
    for source_image, rows in list(grouped)[:max_images]:
        image = cv2.imread(str(source_image), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for row in rows.itertuples(index=False):
            landmark = int(row.landmark_index)
            target = np.rint([row.target_x, row.target_y]).astype(int)
            cv2.circle(canvas, tuple(target), 4, _TARGET_COLOR, 1)
            cv2.putText(
                canvas,
                f"T{landmark}",
                tuple(target + np.array([4, -4])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                _TARGET_COLOR,
                1,
                cv2.LINE_AA,
            )
            if row.pred_x is None or row.pred_y is None:
                continue
            prediction = np.rint([row.pred_x, row.pred_y]).astype(int)
            cv2.drawMarker(
                canvas,
                tuple(prediction),
                _PREDICTION_COLOR,
                markerType=cv2.MARKER_CROSS,
                markerSize=9,
                thickness=1,
            )
            cv2.putText(
                canvas,
                f"P{landmark}",
                tuple(prediction + np.array([4, 12])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                _PREDICTION_COLOR,
                1,
                cv2.LINE_AA,
            )
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / _safe_overlay_name(str(source_image))
        if not cv2.imwrite(str(output), canvas):
            raise OSError(f"failed to write evaluation QC overlay: {output}")
        written.append(output)
    return written


def export_evaluation(report: EvaluationReport, output_dir: Path) -> dict[str, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics_path = destination / "metrics.json"
    csv_path = destination / "predictions.csv"
    parquet_path = destination / "predictions.parquet"
    metrics_path.write_text(
        json.dumps(report.metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    report.predictions.to_csv(csv_path, index=False)
    outputs = {"metrics": metrics_path, "csv": csv_path}
    try:
        report.predictions.to_parquet(parquet_path, index=False)
        outputs["parquet"] = parquet_path
    except (ImportError, ModuleNotFoundError, ValueError):
        pass
    overlays = export_qc_overlays(report, destination)
    if overlays:
        outputs["qc"] = destination / "qc"
    return outputs
