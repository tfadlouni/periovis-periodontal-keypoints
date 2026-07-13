# Periodontal Keypoint Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone native-Windows research pipeline that parses the paper dataset, generates segmentation-derived periodontal crops, trains HRNet-W32/W48 to predict seven internal landmarks, and evaluates the six required landmarks with exact paper-compatible PRCK@0.05.

**Architecture:** The project uses a manifest-first data layer, deterministic geometry metadata, Ultralytics only for tooth segmentation, pure-PyTorch HRNet for landmark prediction, and original-image-coordinate evaluation. Each stage writes versioned artifacts so preprocessing, training, and evaluation can be independently reproduced and audited.

**Tech Stack:** Python 3.11, PyTorch 2.4+, torchvision, Ultralytics 8.2.102, OpenCV, NumPy, pandas, PyYAML, pydantic, pytest, TensorBoard, native Windows with CUDA on an RTX 3090.

## Global Constraints

- Primary platform: native Windows with NVIDIA RTX 3090.
- Do not add MMCV or MMPose.
- Preserve the supplied five folds exactly.
- Ground-truth tooth boxes define the primary keypoint samples.
- Segmentation-derived orientation is used only where explicitly configured.
- Internally predict seven landmarks: CEJ-m, BL-m, RL-m, CEJ-d, BL-d, RL-d, RL-c.
- Report six derived landmarks; single-rooted teeth use RL-c for both reported root references.
- PRCK@0.05 must reproduce the repository's image-level mean-box-diagonal normalization exactly.
- Missing masks, failed crops, and invalid predictions must be recorded; never silently discarded.
- Select checkpoints using validation PRCK@0.05, not training loss.
- Initial model is landmark-only; anatomical or multi-task losses are deferred.
- No claim that PRCK@0.05 >= 0.90 is guaranteed.

---

## Planned File Structure

```text
periovis/
├── pyproject.toml
├── requirements-windows.txt
├── configs/
│   ├── base.yaml
│   ├── hrnet_w32.yaml
│   └── hrnet_w48.yaml
├── scripts/
│   ├── validate_dataset.py
│   ├── build_manifest.py
│   ├── preprocess_crops.py
│   ├── train_fold.py
│   ├── evaluate_fold.py
│   ├── evaluate_holdout.py
│   └── run_smoke_tests.ps1
├── src/periovis/
│   ├── config.py
│   ├── constants.py
│   ├── data/
│   │   ├── schemas.py
│   │   ├── labels.py
│   │   ├── manifest.py
│   │   ├── validation.py
│   │   └── dataset.py
│   ├── geometry/
│   │   ├── affine.py
│   │   ├── orientation.py
│   │   ├── crops.py
│   │   └── flips.py
│   ├── segmentation/
│   │   ├── predictor.py
│   │   └── matching.py
│   ├── models/
│   │   ├── hrnet.py
│   │   ├── heads.py
│   │   ├── heatmaps.py
│   │   └── decoding.py
│   ├── training/
│   │   ├── engine.py
│   │   ├── checkpoint.py
│   │   └── reproducibility.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── evaluator.py
│   │   └── exports.py
│   ├── visualization/
│   │   └── qc.py
│   └── utils/
│       ├── hashing.py
│       └── logging.py
└── tests/
    ├── fixtures/
    ├── unit/
    ├── integration/
    └── smoke/
```

---

### Task 1: Project Bootstrap and Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `requirements-windows.txt`
- Create: `configs/base.yaml`
- Create: `configs/hrnet_w32.yaml`
- Create: `configs/hrnet_w48.yaml`
- Create: `src/periovis/config.py`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Produces: `load_config(path: Path) -> AppConfig`
- Produces: immutable Pydantic models `DataConfig`, `CropConfig`, `ModelConfig`, `TrainConfig`, `EvalConfig`, `AppConfig`

- [ ] **Step 1: Write the failing configuration test**

```python
from pathlib import Path
from periovis.config import load_config


def test_load_config_resolves_paths_and_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "dataset_root: ./data\n"
        "output_root: ./outputs\n"
        "segmentation_weights: ./best.pt\n"
        "model:\n  variant: w32\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.dataset_root == (tmp_path / "data").resolve()
    assert cfg.crop.input_size == 512
    assert cfg.model.num_keypoints == 7
    assert cfg.eval.prck_threshold == 0.05
```

- [ ] **Step 2: Run the test and verify failure**

Run: `python -m pytest tests/unit/test_config.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'periovis'`.

- [ ] **Step 3: Implement typed configuration loading**

```python
# src/periovis/config.py
from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class CropConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    input_size: int = 512
    heatmap_size: int = 128
    horizontal_margin: float = 0.35
    coronal_margin: float = 0.25
    apical_margin: float = 0.35


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    variant: Literal["w32", "w48"]
    num_keypoints: int = 7
    pretrained: bool = True
    freeze_batch_norm: bool = True


class TrainConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    epochs: int = 150
    batch_size: int = 4
    gradient_accumulation: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 21
    amp: bool = True


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    prck_threshold: float = 0.05
    include_failures: bool = True


class AppConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_root: Path
    output_root: Path
    segmentation_weights: Path
    crop: CropConfig = Field(default_factory=CropConfig)
    model: ModelConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @model_validator(mode="after")
    def validate_sizes(self) -> "AppConfig":
        if self.crop.input_size % self.crop.heatmap_size != 0:
            raise ValueError("input_size must be divisible by heatmap_size")
        return self


def load_config(path: Path) -> AppConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("dataset_root", "output_root", "segmentation_weights"):
        raw[key] = (path.parent / raw[key]).resolve()
    return AppConfig.model_validate(raw)
```

- [ ] **Step 4: Run the test and verify pass**

Run: `python -m pytest tests/unit/test_config.py -v`

Expected: PASS.

- [ ] **Step 5: Add dependencies and install editable package**

`requirements-windows.txt` must pin `ultralytics==8.2.102`, `pydantic>=2.7,<3`, `opencv-python>=4.10,<5`, `numpy>=1.26,<3`, `pandas>=2.2,<3`, `PyYAML>=6,<7`, `pytest>=8,<9`, and `tensorboard>=2.17,<3`. PyTorch is installed separately with the CUDA wheel documented in `pyproject.toml` comments.

Run: `python -m pip install -e .`

Expected: package installs without errors.

- [ ] **Step 6: Commit**

```powershell
git add pyproject.toml requirements-windows.txt configs src/periovis/config.py tests/unit/test_config.py
git commit -m "chore: bootstrap periovis configuration"
```

---

### Task 2: Annotation Schemas and Parsers

**Files:**
- Create: `src/periovis/constants.py`
- Create: `src/periovis/data/schemas.py`
- Create: `src/periovis/data/labels.py`
- Test: `tests/unit/test_labels.py`
- Create fixtures: `tests/fixtures/standard_label.txt`, `tests/fixtures/rotation_label.txt`, `tests/fixtures/segmentation_label.txt`

**Interfaces:**
- Produces: `parse_standard_label(path: Path) -> list[ToothAnnotation]`
- Produces: `parse_rotation_label(path: Path) -> list[RotationAnnotation]`
- Produces: `parse_segmentation_label(path: Path) -> list[PolygonAnnotation]`
- Produces: `derive_reported_keypoints(annotation: ToothAnnotation) -> DerivedSixKeypoints`

- [ ] **Step 1: Write parser and root-derivation tests**

```python
from pathlib import Path
import numpy as np
from periovis.data.labels import parse_standard_label, derive_reported_keypoints


def test_standard_label_has_eleven_keypoints() -> None:
    annotations = parse_standard_label(Path("tests/fixtures/standard_label.txt"))
    assert len(annotations) == 1
    assert annotations[0].keypoints.shape == (11, 3)


def test_single_root_uses_rlc_for_both_reported_roots() -> None:
    ann = parse_standard_label(Path("tests/fixtures/standard_label.txt"))[0]
    six = derive_reported_keypoints(ann)
    np.testing.assert_allclose(six.xy[2], ann.keypoints[6, :2])
    np.testing.assert_allclose(six.xy[5], ann.keypoints[6, :2])
    assert six.source_indices.tolist() == [0, 1, 6, 3, 4, 6]
```

- [ ] **Step 2: Run tests and verify failure**

Run: `python -m pytest tests/unit/test_labels.py -v`

Expected: FAIL because parser modules do not exist.

- [ ] **Step 3: Implement strict schemas and parsing**

`ToothAnnotation` stores `class_id`, normalized `bbox_xywh`, `keypoints` as a float32 `(11,3)` array, source path, and row number. Parsing must reject rows not containing exactly 38 tokens and include file/row information in the exception.

```python
# src/periovis/constants.py
INTERNAL_KEYPOINT_INDICES = (0, 1, 2, 3, 4, 5, 6)
FLIP_INDEX_7 = (3, 4, 5, 0, 1, 2, 6)
SINGLE_ROOT_CLASS = 0
DOUBLE_ROOT_CLASS = 1
TRIPLE_ROOT_CLASS = 2
```

```python
# derivation core
if annotation.class_id == SINGLE_ROOT_CLASS:
    indices = np.array([0, 1, 6, 3, 4, 6])
else:
    indices = np.array([0, 1, 2, 3, 4, 5])
```

- [ ] **Step 4: Run tests and verify pass**

Run: `python -m pytest tests/unit/test_labels.py -v`

Expected: PASS.

- [ ] **Step 5: Add malformed-row tests**

Test zero-length rows, nonnumeric values, out-of-range normalized coordinates, and incorrect token counts. Each assertion must verify the exception includes the filename and one-based row number.

- [ ] **Step 6: Commit**

```powershell
git add src/periovis/constants.py src/periovis/data tests/fixtures tests/unit/test_labels.py
git commit -m "feat: parse periodontal annotations"
```

---

### Task 3: Dataset Manifest, Hashing, and Split Audit

**Files:**
- Create: `src/periovis/utils/hashing.py`
- Create: `src/periovis/data/manifest.py`
- Create: `src/periovis/data/validation.py`
- Create: `scripts/build_manifest.py`
- Create: `scripts/validate_dataset.py`
- Test: `tests/unit/test_manifest.py`

**Interfaces:**
- Produces: `build_manifest(dataset_root: Path) -> pd.DataFrame`
- Produces: `validate_manifest(df: pd.DataFrame) -> ValidationReport`
- Manifest columns include `split`, `fold`, `image_path`, `standard_label_path`, `rotation_label_path`, `sha256`, `width`, `height`.

- [ ] **Step 1: Write duplicate and pairing tests**

```python
from periovis.data.validation import validate_manifest


def test_duplicate_hash_across_train_and_holdout_is_error(sample_manifest):
    sample_manifest.loc[1, "sha256"] = sample_manifest.loc[0, "sha256"]
    report = validate_manifest(sample_manifest)
    assert report.ok is False
    assert any("cross-split duplicate" in e for e in report.errors)
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/unit/test_manifest.py -v`

Expected: FAIL because manifest APIs do not exist.

- [ ] **Step 3: Implement manifest building and validation**

Use chunked SHA-256 hashing. Match images and labels by stem. Preserve fold names exactly. Detect duplicate hashes across train, validation, holdout, and external. Treat standard and rotating labels as linked metadata for one image row.

- [ ] **Step 4: Run tests and sample validation**

Run:

```powershell
python -m pytest tests/unit/test_manifest.py -v
python scripts/build_manifest.py --config configs/hrnet_w32.yaml --output outputs/manifest.csv
python scripts/validate_dataset.py --manifest outputs/manifest.csv
```

Expected: tests pass; sample archive either validates or emits explicit, actionable missing-file errors without a traceback.

- [ ] **Step 5: Commit**

```powershell
git add src/periovis/utils/hashing.py src/periovis/data/manifest.py src/periovis/data/validation.py scripts/build_manifest.py scripts/validate_dataset.py tests/unit/test_manifest.py
git commit -m "feat: add dataset manifest and split audit"
```

---

### Task 4: Geometry Primitives and Exact Affine Round Trips

**Files:**
- Create: `src/periovis/geometry/affine.py`
- Create: `src/periovis/geometry/flips.py`
- Test: `tests/unit/test_affine.py`
- Test: `tests/unit/test_flips.py`

**Interfaces:**
- Produces: `AffineTransform(matrix: np.ndarray, inverse: np.ndarray)`
- Produces: `transform_points(points_xy: np.ndarray, matrix: np.ndarray) -> np.ndarray`
- Produces: `horizontal_flip_keypoints(points: np.ndarray, visibility: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]`

- [ ] **Step 1: Write synthetic round-trip tests**

```python
import numpy as np
from periovis.geometry.affine import build_rotation_letterbox_transform, transform_points


def test_affine_round_trip_is_subquarter_pixel() -> None:
    points = np.array([[10.5, 20.25], [200.0, 150.0]], dtype=np.float64)
    transform = build_rotation_letterbox_transform(
        center_xy=(120.0, 100.0), angle_deg=17.0,
        source_box_xyxy=(20.0, 10.0, 220.0, 210.0), output_size=512,
    )
    restored = transform_points(transform_points(points, transform.matrix), transform.inverse)
    assert np.max(np.linalg.norm(restored - points, axis=1)) <= 0.25
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/unit/test_affine.py tests/unit/test_flips.py -v`

Expected: FAIL.

- [ ] **Step 3: Implement homogeneous 3x3 transforms**

Build transforms by composing translation-to-origin, rotation, crop translation, uniform scale, and letterbox translation. Compute inverse with `np.linalg.inv`; never derive inverse manually.

- [ ] **Step 4: Implement seven-landmark horizontal flip**

Use `FLIP_INDEX_7 = [3,4,5,0,1,2,6]`. Flip x as `width - 1 - x`, then reorder coordinates and visibility arrays.

- [ ] **Step 5: Run tests and verify pass**

Run: `python -m pytest tests/unit/test_affine.py tests/unit/test_flips.py -v`

Expected: PASS with maximum round-trip error below 0.25 pixel.

- [ ] **Step 6: Commit**

```powershell
git add src/periovis/geometry tests/unit/test_affine.py tests/unit/test_flips.py
git commit -m "feat: add deterministic landmark geometry"
```

---

### Task 5: Segmentation Inference and One-to-One Mask Matching

**Files:**
- Create: `src/periovis/segmentation/predictor.py`
- Create: `src/periovis/segmentation/matching.py`
- Test: `tests/unit/test_mask_matching.py`
- Test: `tests/integration/test_segmentation_weights.py`

**Interfaces:**
- Produces: `ToothSegmentationPredictor.predict(image_path: Path) -> list[MaskPrediction]`
- Produces: `match_masks_to_boxes(masks, boxes, config) -> list[MaskMatch]`
- `MaskMatch.status` is one of `mask_matched`, `mask_ambiguous`, `mask_missing`, `segmentation_failed`.

- [ ] **Step 1: Write deterministic matching tests**

Construct synthetic masks and boxes where greedy assignment would duplicate a mask. Assert the Hungarian or globally sorted one-to-one matcher assigns each mask at most once and reports ambiguity when the top two scores differ by less than the configured margin.

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/unit/test_mask_matching.py -v`

Expected: FAIL.

- [ ] **Step 3: Implement segmentation wrapper**

Load `YOLO(str(weights_path))` lazily, call `predict(save=False, verbose=False)`, resize masks to original image dimensions, and return confidence plus original-coordinate boolean masks. Empty outputs return an empty list rather than raising.

- [ ] **Step 4: Implement matching score**

```python
score = 0.60 * mask_box_iou + 0.25 * overlap_fraction + 0.15 * centroid_containment
```

Reject below `minimum_score`. Record top score, second score, IoU, overlap fraction, and normalized centroid distance.

- [ ] **Step 5: Verify uploaded weights on CPU**

Run: `python -m pytest tests/integration/test_segmentation_weights.py -v --seg-weights C:\path\to\best.pt`

Expected: model loads and returns a list; skip with a clear message when weights are not supplied.

- [ ] **Step 6: Commit**

```powershell
git add src/periovis/segmentation tests/unit/test_mask_matching.py tests/integration/test_segmentation_weights.py
git commit -m "feat: add tooth segmentation and mask matching"
```

---

### Task 6: Orientation, Expanded Periodontal Crops, and QC

**Files:**
- Create: `src/periovis/geometry/orientation.py`
- Create: `src/periovis/geometry/crops.py`
- Create: `src/periovis/visualization/qc.py`
- Create: `scripts/preprocess_crops.py`
- Test: `tests/unit/test_orientation.py`
- Test: `tests/unit/test_crops.py`

**Interfaces:**
- Produces: `estimate_axis_deg(mask: np.ndarray) -> float`
- Produces: `build_periodontal_crop(...) -> CropRecord`
- `CropRecord` stores image path, tooth index, status, angle, forward/inverse matrices, transformed keypoints, visibility, and crop path.

- [ ] **Step 1: Write orientation tests with rotated ellipses**

Generate binary ellipses at -35°, 0°, and 42°. Assert wrapped angular error is <= 1.0° after largest-component filtering.

- [ ] **Step 2: Write crop-containment test**

Create a tooth box with a visible BL point outside the mask but inside the configured expanded box. Assert the transformed point remains inside `[0, input_size)`.

- [ ] **Step 3: Run and verify failure**

Run: `python -m pytest tests/unit/test_orientation.py tests/unit/test_crops.py -v`

Expected: FAIL.

- [ ] **Step 4: Implement orientation and crop construction**

Use PCA or second moments on the largest component. Anchor crop dimensions to the ground-truth box, expand horizontally and separately in coronal/apical directions, rotate around tooth center, and letterbox with a constant grayscale border equal to the crop median.

- [ ] **Step 5: Add polarity variants**

For Mode B, save both roots-down candidate and its 180° counterpart. For Mode A, use the supplied rotation annotation to select canonical roots-down orientation deterministically.

- [ ] **Step 6: Add fail-fast landmark containment**

If any visible target lies outside the generated crop, set status `preprocessing_failed`, record the offending landmark indices, and do not include the sample in training until the margin configuration is corrected.

- [ ] **Step 7: Generate visual QC sheets**

Each sheet must show original box, matched mask, axis, expanded crop region, canonical crop, and transformed landmark labels.

Run: `python scripts/preprocess_crops.py --config configs/hrnet_w32.yaml --fold 0 --limit 20 --qc`

Expected: metadata JSONL and QC PNG files are created.

- [ ] **Step 8: Commit**

```powershell
git add src/periovis/geometry src/periovis/visualization scripts/preprocess_crops.py tests/unit/test_orientation.py tests/unit/test_crops.py
git commit -m "feat: generate oriented periodontal crops"
```

---

### Task 7: Heatmap Targets, DARK Decoder, and Metric Parity

**Files:**
- Create: `src/periovis/models/heatmaps.py`
- Create: `src/periovis/models/decoding.py`
- Create: `src/periovis/evaluation/metrics.py`
- Test: `tests/unit/test_heatmaps.py`
- Test: `tests/unit/test_dark_decoder.py`
- Test: `tests/unit/test_prck_parity.py`

**Interfaces:**
- Produces: `generate_gaussian_heatmaps(points, visibility, size, sigma) -> tuple[Tensor, Tensor]`
- Produces: `decode_dark(heatmaps: Tensor) -> Tensor`
- Produces: `paper_prck(predictions, targets, image_boxes, threshold=0.05) -> PRCKResult`

- [ ] **Step 1: Write heatmap center and visibility tests**

Assert a visible integer-coordinate target peaks at the expected heatmap cell and an invisible target produces an all-zero heatmap with zero loss weight.

- [ ] **Step 2: Write subpixel decoder test**

Create an analytic Gaussian centered at `(31.35, 42.70)` and assert DARK decoding error is lower than raw argmax and below 0.15 heatmap pixel.

- [ ] **Step 3: Write exact PRCK fixture test**

Use two boxes with known widths/heights and visible points straddling the strict `< 0.05 * diag` boundary. Assert exact numerator and denominator values, including strict inequality.

- [ ] **Step 4: Run and verify failure**

Run: `python -m pytest tests/unit/test_heatmaps.py tests/unit/test_dark_decoder.py tests/unit/test_prck_parity.py -v`

Expected: FAIL.

- [ ] **Step 5: Implement heatmaps, DARK, and exact paper metric**

Compute one image-level diagonal per radiograph from mean ground-truth width and height in original pixels. Pool counts across the fold. Do not normalize by individual tooth boxes for the primary metric.

- [ ] **Step 6: Add repository parity fixture**

Create a fixture copied from a small, manually verified repository example and assert exact numerator/denominator agreement for all seven internal and six reported points.

- [ ] **Step 7: Run and verify pass**

Run: `python -m pytest tests/unit/test_heatmaps.py tests/unit/test_dark_decoder.py tests/unit/test_prck_parity.py -v`

Expected: PASS.

- [ ] **Step 8: Commit**

```powershell
git add src/periovis/models/heatmaps.py src/periovis/models/decoding.py src/periovis/evaluation/metrics.py tests/unit/test_heatmaps.py tests/unit/test_dark_decoder.py tests/unit/test_prck_parity.py tests/fixtures
git commit -m "feat: add heatmaps decoding and PRCK parity"
```

---

### Task 8: HRNet-W32/W48 Model Implementation

**Files:**
- Create: `src/periovis/models/hrnet.py`
- Create: `src/periovis/models/heads.py`
- Test: `tests/unit/test_hrnet.py`

**Interfaces:**
- Produces: `build_hrnet(variant: str, num_keypoints: int, pretrained: bool, freeze_batch_norm: bool) -> nn.Module`
- Model input: `(N,1,512,512)`
- Model output: `(N,7,128,128)` by default.

- [ ] **Step 1: Write shape and grayscale initialization tests**

```python
import torch
from periovis.models.hrnet import build_hrnet


def test_hrnet_w32_output_shape() -> None:
    model = build_hrnet("w32", 7, pretrained=False, freeze_batch_norm=True)
    output = model(torch.randn(1, 1, 512, 512))
    assert output.shape == (1, 7, 128, 128)
```

Also test that converting a synthetic RGB convolution to grayscale equals the channel mean.

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/unit/test_hrnet.py -v`

Expected: FAIL.

- [ ] **Step 3: Implement focused HRNet modules**

Implement stem, transition layers, high-resolution stages, multi-resolution fusion, and a final 1x1 seven-channel heatmap head. Keep W32/W48 stage widths data-driven from a small variant table rather than duplicated classes.

- [ ] **Step 4: Implement pretrained loading adapter**

Load a torchvision-compatible or explicitly downloaded ImageNet HRNet checkpoint; average RGB first-convolution weights across channel dimension. Log missing/unexpected keys and fail when the backbone coverage is below 95%.

- [ ] **Step 5: Freeze BatchNorm correctly**

Set BatchNorm modules to evaluation mode and `requires_grad=False` when configured, including after every call to `model.train()` via an overridden helper.

- [ ] **Step 6: Run tests for W32 and W48**

Run: `python -m pytest tests/unit/test_hrnet.py -v`

Expected: PASS for both variants without downloading weights when `pretrained=False`.

- [ ] **Step 7: Commit**

```powershell
git add src/periovis/models/hrnet.py src/periovis/models/heads.py tests/unit/test_hrnet.py
git commit -m "feat: implement grayscale HRNet landmark models"
```

---

### Task 9: Dataset Loader and Augmentation

**Files:**
- Create: `src/periovis/data/dataset.py`
- Test: `tests/unit/test_dataset.py`

**Interfaces:**
- Produces: `PeriodontalCropDataset(records, config, training: bool)`
- Sample dictionary keys: `image`, `heatmaps`, `target_weights`, `keypoints_crop`, `keypoints_original`, `visibility`, `metadata`.

- [ ] **Step 1: Write deterministic sample and flip tests**

Set a fixed seed, request the same index twice, and assert identical outputs. Force horizontal flip and assert exact seven-point remapping and six-point derivation.

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/unit/test_dataset.py -v`

Expected: FAIL.

- [ ] **Step 3: Implement grayscale loading and normalization**

Load images as unchanged grayscale, convert to float32, robustly scale using configured percentile clipping, then standardize with training-set mean/std stored in preprocessing metadata.

- [ ] **Step 4: Implement mild augmentations**

Use deterministic parameter sampling for brightness, contrast, gamma, Gaussian noise, blur/sharpen, residual rotation, translation, scale, and horizontal flip. Apply geometric transforms jointly to image and keypoints; reject transformations that move visible targets out of frame.

- [ ] **Step 5: Run tests and verify pass**

Run: `python -m pytest tests/unit/test_dataset.py -v`

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add src/periovis/data/dataset.py tests/unit/test_dataset.py
git commit -m "feat: add periodontal crop dataset"
```

---

### Task 10: Training Engine, Checkpoints, and Tiny-Set Overfit Gate

**Files:**
- Create: `src/periovis/training/reproducibility.py`
- Create: `src/periovis/training/checkpoint.py`
- Create: `src/periovis/training/engine.py`
- Create: `scripts/train_fold.py`
- Test: `tests/integration/test_training_step.py`
- Test: `tests/integration/test_checkpoint_resume.py`
- Create: `tests/smoke/test_tiny_overfit.py`

**Interfaces:**
- Produces: `Trainer.fit() -> TrainingSummary`
- Produces: `save_checkpoint(...)` and `load_checkpoint(...)`
- Produces CLI: `python scripts/train_fold.py --config ... --fold 0 --mode A|B`

- [ ] **Step 1: Write one-step training test**

Use a tiny synthetic dataset and a lightweight W32 model. Assert finite loss, changed parameters, and finite gradients.

- [ ] **Step 2: Write checkpoint round-trip test**

Train one step, save, reload into a fresh model/optimizer/scaler, and assert model tensors plus epoch/global-step metadata match exactly.

- [ ] **Step 3: Run and verify failure**

Run: `python -m pytest tests/integration/test_training_step.py tests/integration/test_checkpoint_resume.py -v`

Expected: FAIL.

- [ ] **Step 4: Implement reproducible training loop**

Use AdamW, warmup plus cosine decay, AMP through `torch.amp`, gradient accumulation, gradient clipping, NaN detection, TensorBoard logging, and validation after each epoch. Save `last.pt` every epoch and `best_prck005.pt` only when validation PRCK improves.

- [ ] **Step 5: Persist complete experiment state**

Checkpoint must include model, optimizer, scheduler, scaler, epoch, global step, best metric, Python/NumPy/Torch RNG states, resolved config, manifest hash, Git commit, and environment package list.

- [ ] **Step 6: Implement tiny-set overfit command**

Train on 16-32 crops with augmentation disabled. Gate passes when training PRCK@0.05 reaches at least 0.98 and heatmap loss decreases by at least 95% from its initial value. The thresholds are engineering validation criteria, not scientific results.

Run: `python -m pytest tests/smoke/test_tiny_overfit.py -v -m slow`

Expected: PASS on CUDA; test may be explicitly skipped on CPU.

- [ ] **Step 7: Commit**

```powershell
git add src/periovis/training scripts/train_fold.py tests/integration tests/smoke/test_tiny_overfit.py
git commit -m "feat: add reproducible landmark training"
```

---

### Task 11: Evaluation, Polarity Selection, and Original-Coordinate Exports

**Files:**
- Create: `src/periovis/evaluation/evaluator.py`
- Create: `src/periovis/evaluation/exports.py`
- Create: `scripts/evaluate_fold.py`
- Create: `scripts/evaluate_holdout.py`
- Test: `tests/integration/test_end_to_end_inference.py`

**Interfaces:**
- Produces: `Evaluator.evaluate(records, checkpoint) -> EvaluationReport`
- Produces CSV/Parquet predictions with original-image coordinates and statuses.
- Produces JSON metrics with coverage, overall and per-landmark PRCK@0.05, NME, pixel summaries, and rotation error.

- [ ] **Step 1: Write synthetic end-to-end inference test**

Use an identity model that emits known heatmaps. Verify crop decoding, inverse affine mapping, six-point root derivation, and PRCK computation return expected original-image coordinates and counts.

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/integration/test_end_to_end_inference.py -v`

Expected: FAIL.

- [ ] **Step 3: Implement dual-polarity selection**

For Mode B, run both crop orientations. Score each as:

```python
score = mean_visible_peak_confidence - 0.25 * anatomical_violation_penalty
```

The initial anatomical penalty only checks mesial/distal ordering and whether CEJ-to-root direction is coherent; it does not alter coordinates. Record both scores and the selected orientation.

- [ ] **Step 4: Implement full-coverage accounting**

Every expected tooth-landmark pair must appear in exports. Failures use null coordinates, status fields, and count in coverage denominators according to the configured full-coverage policy. Matched-only metrics are separate diagnostics.

- [ ] **Step 5: Write fold and holdout CLIs**

Run:

```powershell
python scripts/evaluate_fold.py --config configs/hrnet_w32.yaml --fold 0 --checkpoint outputs/.../best_prck005.pt
python scripts/evaluate_holdout.py --config configs/hrnet_w32.yaml --checkpoints outputs/fold0.pt outputs/fold1.pt outputs/fold2.pt outputs/fold3.pt outputs/fold4.pt
```

Expected: metrics JSON, predictions Parquet/CSV, and QC figures are created.

- [ ] **Step 6: Commit**

```powershell
git add src/periovis/evaluation scripts/evaluate_fold.py scripts/evaluate_holdout.py tests/integration/test_end_to_end_inference.py
git commit -m "feat: add original-coordinate evaluation"
```

---

### Task 12: CUDA, AMP, Determinism, and Windows Smoke Tests

**Files:**
- Create: `tests/smoke/test_cuda.py`
- Create: `tests/smoke/test_amp.py`
- Create: `tests/smoke/test_deterministic_eval.py`
- Create: `scripts/run_smoke_tests.ps1`
- Modify: `README.md`

**Interfaces:**
- Produces one PowerShell command that verifies environment, segmentation weights, CUDA, AMP, checkpointing, deterministic evaluation, and tiny-set overfit prerequisites.

- [ ] **Step 1: Write CUDA and AMP tests**

Assert W32 forward/backward succeeds on CUDA, gradients are finite, and AMP produces finite loss. Skip with an explicit reason when CUDA is unavailable.

- [ ] **Step 2: Write deterministic evaluation test**

Run the same checkpoint and fixed records twice and assert prediction arrays plus metric JSON are bitwise identical or within `1e-7` where nondeterministic CUDA kernels cannot be disabled.

- [ ] **Step 3: Create PowerShell smoke script**

```powershell
$ErrorActionPreference = "Stop"
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -m pytest tests/unit -q
python -m pytest tests/integration -q --seg-weights $env:PERIOVIS_SEG_WEIGHTS
python -m pytest tests/smoke/test_cuda.py tests/smoke/test_amp.py tests/smoke/test_deterministic_eval.py -q
```

- [ ] **Step 4: Run on the target Windows machine**

Run: `powershell -ExecutionPolicy Bypass -File scripts/run_smoke_tests.ps1`

Expected: all unit, integration, CUDA, and AMP checks pass. Record exact GPU, driver, CUDA, Python, PyTorch, and Ultralytics versions.

- [ ] **Step 5: Commit**

```powershell
git add tests/smoke scripts/run_smoke_tests.ps1 README.md
git commit -m "test: add Windows RTX 3090 smoke suite"
```

---

### Task 13: One-Fold Acceptance Run and Reproducibility Package

**Files:**
- Modify: `README.md`
- Create: `docs/experiment-protocol.md`
- Create: `docs/result-schema.md`
- Create: `scripts/package_run.py`
- Test: `tests/integration/test_package_run.py`

**Interfaces:**
- Produces a self-contained experiment directory with resolved config, manifests, hashes, checkpoints, raw predictions, metrics, logs, environment, and figures.

- [ ] **Step 1: Write package completeness test**

Create a fake run directory and assert the packager rejects missing `resolved_config.yaml`, `manifest.sha256`, `metrics.json`, `predictions.parquet`, `environment.txt`, or `git_commit.txt`.

- [ ] **Step 2: Implement run packaging**

Package without copying source radiographs or protected patient data. Store relative source identifiers and cryptographic hashes only.

- [ ] **Step 3: Execute the acceptance sequence on fold 0**

```powershell
python scripts/validate_dataset.py --manifest outputs/manifest.csv
python scripts/preprocess_crops.py --config configs/hrnet_w32.yaml --fold 0 --qc
python scripts/train_fold.py --config configs/hrnet_w32.yaml --fold 0 --mode A --tiny-overfit
python scripts/train_fold.py --config configs/hrnet_w32.yaml --fold 0 --mode A
python scripts/evaluate_fold.py --config configs/hrnet_w32.yaml --fold 0 --checkpoint outputs/.../best_prck005.pt
python scripts/package_run.py --run-dir outputs/...
```

Expected: all design acceptance gates pass for W32 on one fold and a complete reproducibility package is generated.

- [ ] **Step 4: Repeat model smoke run for W48**

Run at least one epoch plus evaluation to verify memory, output shapes, checkpointing, and exports before launching full training.

- [ ] **Step 5: Commit**

```powershell
git add README.md docs/experiment-protocol.md docs/result-schema.md scripts/package_run.py tests/integration/test_package_run.py
git commit -m "docs: add one-fold acceptance workflow"
```

---

### Task 14: Five-Fold, Holdout, and External Orchestration

**Files:**
- Create: `scripts/run_five_folds.ps1`
- Create: `scripts/evaluate_external.py`
- Create: `src/periovis/evaluation/aggregate.py`
- Test: `tests/unit/test_aggregate.py`

**Interfaces:**
- Produces fold mean/std reports and locked ensemble evaluation on holdout and external sets.

- [ ] **Step 1: Write aggregation tests**

Given five fold result fixtures, assert macro fold mean/std, pooled numerator/denominator PRCK, and per-landmark summaries are calculated separately and labeled unambiguously.

- [ ] **Step 2: Implement aggregation**

Never average percentages when pooled numerator/denominator is requested. Emit both fold-distribution statistics and pooled counts.

- [ ] **Step 3: Implement PowerShell orchestration**

The script loops folds 0-4 sequentially, stops on any nonzero exit code, and writes a run index containing checkpoint paths and config hashes.

- [ ] **Step 4: Lock configuration before holdout/external**

Create a SHA-256 of the resolved selected config. Holdout and external scripts must refuse to run if checkpoints were trained under a different config hash.

- [ ] **Step 5: Run final commands**

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_five_folds.ps1 -Config configs/hrnet_w32.yaml -Mode B
python scripts/evaluate_holdout.py --config configs/locked.yaml --run-index outputs/run_index.json
python scripts/evaluate_external.py --config configs/locked.yaml --run-index outputs/run_index.json
```

Expected: five fold reports, locked holdout report, locked external report, raw predictions, coverage, and QC failure summaries.

- [ ] **Step 6: Commit**

```powershell
git add scripts/run_five_folds.ps1 scripts/evaluate_external.py src/periovis/evaluation/aggregate.py tests/unit/test_aggregate.py
git commit -m "feat: orchestrate final periodontal experiments"
```

---

## Plan Self-Review

- **Spec coverage:** Dataset parsing, five-fold preservation, mask matching, orientation, expanded crops, seven internal landmarks, six-point derivation, HRNet-W32/W48, DARK decoding, exact PRCK, full-coverage reporting, holdout/external locking, CPU/CUDA/AMP tests, tiny-set overfit, and reproducibility packaging are each mapped to explicit tasks.
- **Deferred scope preserved:** No multi-task anatomy heads, chart integration, staging, grading, or treatment logic is included.
- **Type consistency:** `CropRecord`, `MaskMatch`, `AppConfig`, `PRCKResult`, and evaluation outputs are introduced before downstream use and have stable names throughout the plan.
- **No hidden fallback:** Mode B never substitutes a ground-truth angle after segmentation failure.
- **No metric drift:** Primary PRCK uses the paper's image-level mean-box diagonal and strict less-than threshold.
