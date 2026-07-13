# Periodontal Keypoint Localization Pipeline — Design Specification

**Status:** Approved design, frozen for implementation planning  
**Date:** 2026-07-12  
**Primary platform:** Native Windows, NVIDIA RTX 3090  
**Primary endpoint:** PRCK@0.05 for periodontal landmarks on periapical radiographs

## 1. Objective

Build a standalone, reproducible Windows-native research pipeline that improves strict periodontal landmark localization over the published Bone-Loss-Keypoint-Detection baseline. The system will use the paper's supplied five folds, holdout set, external set, auxiliary tooth-segmentation dataset, and the supplied YOLOv8n-seg `best.pt` weights.

The main scientific question is whether stronger high-resolution landmark models and segmentation-derived canonical tooth crops improve PRCK@0.05. Multi-task anatomical supervision is deferred until the simpler landmark-only system has been fully characterized.

The project must not claim that PRCK@0.05 >= 0.90 is guaranteed. That value is an aspirational benchmark. All results must be reported at full coverage, with failures included rather than silently discarded.

## 2. Scope

### Included

- Parsing the paper's standard-box, rotating-box, and segmentation annotations.
- Preserving the supplied five-fold split exactly.
- Using ground-truth tooth identity and standard bounding boxes for the primary keypoint experiment.
- Using the trained tooth-segmentation model to estimate tooth masks and orientation.
- Producing expanded, orientation-normalized periodontal crops.
- Training HRNet-W32 and HRNet-W48 keypoint models.
- Predicting seven internal landmarks and deriving the six required clinical landmarks.
- Exact reproduction of the paper's PRCK@0.05 implementation.
- Holdout and external-set evaluation.
- Automated geometry, metric, dataset, CPU, and CUDA tests.
- Optional segmentation fine-tuning if the supplied model is inadequate.

### Deferred

- Complete periodontal diagnosis, staging, grading, chart integration, medical history, prognosis, and treatment recommendations.
- Bone-crest segmentation and multi-task anatomical heads until the landmark-only baseline plateaus.
- Fully automatic tooth detection as a primary endpoint.
- MMPose/MMCV dependency on native Windows.

## 3. Source Data

The supplied sample archive contains:

- `0_Baseline/`
- `1_Experiment/standard_box/`
- `1_Experiment/rotating_box/`
- holdout standard and rotating annotations
- `2_Auxiliary_Segmentation/`
- `3_External_Set/`

The full dataset is expected to follow the same structure. The implementation will accept a configurable dataset root and will never hard-code the sample path.

### Annotation format

Standard-box labels use YOLO pose format:

`class xc yc width height (x y visibility) x 11`

Original landmark order:

0. CEJ-m
1. BL-m
2. RL-m
3. CEJ-d
4. BL-d
5. RL-d
6. RL-c
7. Furcation apex
8. Furcation BL-m
9. Furcation BL-d
10. ARR

Rotating-box labels contain:

`class xc yc width height angle_degrees`

Segmentation labels use Ultralytics polygon format.

## 4. Landmark Definition

The model will internally predict seven landmarks:

1. CEJ-m
2. BL-m
3. RL-m
4. CEJ-d
5. BL-d
6. RL-d
7. RL-c

The reported six-point output is:

- CEJ-m
- BL-m
- derived RL-m
- CEJ-d
- BL-d
- derived RL-d

### Root handling

- Single-rooted tooth: `derived RL-m = RL-c` and `derived RL-d = RL-c`.
- Double-rooted tooth: use RL-m and RL-d.
- Triple-rooted tooth: preserve RL-m, RL-d, and RL-c internally; downstream percentage bone-loss calculations may use the root reference that produces the greatest measured loss, matching the source paper's logic.
- Invisible landmarks are excluded from the corresponding loss and metric denominator.
- RL-c is learned once. It is not duplicated as two separately weighted training targets.

## 5. Experimental Modes

### Mode A — Upper-bound landmark experiment

- Ground-truth tooth box
- Supplied ground-truth rotation annotation
- Landmark model only

Purpose: estimate the attainable landmark accuracy when crop and rotation are controlled.

### Mode B — Primary experiment

- Ground-truth tooth identity and box
- Predicted segmentation mask
- Orientation derived from predicted mask
- Landmark model

Purpose: evaluate the keypoint system while testing whether segmentation-derived orientation improves localization.

### Mode C — Optional end-to-end experiment

- Predicted tooth instances
- Predicted segmentation and orientation
- Landmark model

This mode is secondary and must not be mixed into the primary PRCK claim.

## 6. Tooth Mask Matching

For each ground-truth tooth box:

1. Run the supplied YOLOv8n-seg model on the original radiograph.
2. Convert each predicted mask to original-image coordinates.
3. Match masks to the ground-truth box using a deterministic score combining mask-box IoU, centroid containment, and overlap fraction.
4. Enforce one-to-one matching.
5. Record confidence, IoU, centroid distance, and match status.
6. Do not silently substitute a ground-truth angle when matching fails in Mode B.

Statuses:

- `mask_matched`
- `mask_ambiguous`
- `mask_missing`
- `segmentation_failed`

Mode B reports full-coverage results and stratifies performance by status. A separate matched-only diagnostic may be reported but cannot replace the full-coverage score.

## 7. Orientation and Canonicalization

### Axis estimation

Estimate the principal tooth axis from the matched mask using second-order central moments or PCA on the largest connected component. Remove small disconnected components before orientation estimation.

### Polarity ambiguity

A mask axis determines tilt but not crown-versus-root direction. To avoid brittle heuristics:

- Generate a canonical crop and its 180-degree counterpart.
- During training, use the supplied rotating-box label to enforce roots-down orientation.
- During prediction without ground-truth polarity, evaluate both orientations and select using keypoint confidence plus anatomical consistency.
- Log orientation selection and confidence margin.

### Crop construction

The crop must not be tight to the tooth mask because BL lies outside the tooth boundary.

1. Use the ground-truth tooth box as the spatial anchor in Modes A and B.
2. Expand it by configurable horizontal and vertical periodontal context margins.
3. Rotate around the tooth center.
4. Compute the smallest expanded axis-aligned region that preserves all intended context after rotation.
5. Letterbox to the model input size without anisotropic stretching.
6. Transform landmarks with the exact same affine matrix.
7. Store forward and inverse matrices.

Every visible target landmark must remain inside the crop. Violations are preprocessing errors, not valid training samples.

## 8. Model Architecture

### Primary models

- HRNet-W32
- HRNet-W48

Both will be implemented in pure PyTorch with no MMCV dependency.

### Input

- Original grayscale radiograph crop
- Default size: 512 x 512
- One input channel
- ImageNet-pretrained first convolution initialized by averaging RGB weights

### Output

- Seven heatmaps
- Default heatmap resolution: 128 x 128
- Ablation: 256 x 256 heatmaps if memory permits

### Decoder

- Baseline argmax decoder
- Primary decoder: DARK-compatible subpixel refinement
- Predictions mapped back through the inverse affine transform before evaluation

### Batch normalization

Because 512-pixel HRNet training may require small batches on a 24 GB RTX 3090:

- Begin with frozen BatchNorm statistics.
- Compare with gradient accumulation and, if practical, synchronized alternatives are not required on one GPU.

## 9. Losses

### Initial landmark-only loss

- Visibility-masked mean squared error between predicted and Gaussian target heatmaps.
- Per-landmark weights configurable but default equal among visible unique landmarks.
- RL-c is counted once.

### Optional losses after baseline plateau

- Integral/coordinate consistency loss.
- Soft anatomical ordering loss.
- Boundary proximity loss.
- Multi-task tooth-boundary or bone-crest segmentation losses.

These additions require separate ablation experiments and cannot be introduced into the first HRNet baseline.

## 10. Augmentation

Allowed initial augmentations:

- Mild brightness and contrast changes
- Gamma/exposure perturbation
- Small Gaussian noise
- Mild blur/sharpening
- Small residual rotation after canonicalization
- Small translation and scale
- Horizontal flip with exact mesial/distal remapping

Seven-landmark flip mapping:

`[3, 4, 5, 0, 1, 2, 6]`

Disallowed initially:

- Strong elastic deformation
- Large rotations
- Severe perspective distortion
- Cropping that removes visible landmarks
- Augmentations that alter clinical anatomy without a clear radiographic analogue

## 11. Evaluation

### Exact paper PRCK@0.05

For each radiograph:

1. Calculate the mean ground-truth tooth-box width across all annotated teeth.
2. Calculate the mean ground-truth tooth-box height across all annotated teeth.
3. Define the image-level normalization diagonal:

`diag = sqrt(mean_width^2 + mean_height^2)`

4. A visible landmark is correct when:

`euclidean_error < 0.05 * diag`

5. Pool numerators and denominators across the fold, matching the repository implementation.

Primary reports:

- Overall six-point PRCK@0.05
- Per-landmark PRCK@0.05
- Fold mean and standard deviation
- Holdout PRCK@0.05
- External PRCK@0.05

### Secondary metrics

- NME using the same image-level diagonal
- Pixel error
- Median and 95th-percentile error
- Per-tooth-normalized PRCK@0.05, clearly labeled as secondary
- Crop and orientation failure rates
- Rotation error against supplied rotating-box labels
- Percentage bone-loss error as an exploratory downstream metric

### Coverage

Scores must state coverage. Missing masks, failed crops, and invalid predictions cannot be omitted without a separate full-coverage result.

## 12. Split Integrity

- Preserve supplied folds exactly.
- Do not claim they are patient-level unless patient identifiers demonstrate that fact.
- Audit duplicate image hashes across train, validation, holdout, and external sets.
- Treat standard-box and rotating-box representations of the same image as linked annotations, never as separate image samples.
- Do not tune against holdout or external results.

## 13. Training Protocol

For each of five folds:

1. Validate manifest and hashes.
2. Build or load deterministic preprocessing metadata.
3. Train HRNet-W32.
4. Train HRNet-W48.
5. Select checkpoint using validation PRCK@0.05, not training loss.
6. Save model, optimizer, scheduler, scaler, random states, config, Git commit, and environment metadata.
7. Run fold evaluation and export predictions in original-image coordinates.

After model and hyperparameter selection:

- Lock the configuration.
- Evaluate the selected fold ensemble on holdout.
- Evaluate the locked ensemble on external data.

Suggested initial optimizer settings, to be confirmed during implementation planning:

- AdamW
- mixed precision
- cosine decay with warmup
- early stopping based on PRCK@0.05
- deterministic seed set
- gradient accumulation as needed

## 14. Experiment Sequence

1. Metric parity with repository
2. Dataset parser and visualization
3. Ground-truth crop and rotation upper bound
4. HRNet-W32 at 512/128
5. HRNet-W48 at 512/128
6. DARK decoder
7. 256-resolution heatmaps
8. Segmentation-derived rotation
9. Crop-margin ablation
10. Mild augmentation ablation
11. Optional anatomical losses
12. Optional multi-task model
13. Optional ensemble

Only one major variable should change between adjacent ablations.

## 15. Testing Gates

### Unit tests

- Standard label parsing
- Rotating label parsing
- Segmentation polygon parsing
- Landmark visibility handling
- Root derivation for each tooth class
- Horizontal flip mapping
- Heatmap generation
- DARK decoding
- Forward and inverse affine transforms
- Mask matching
- Orientation estimation
- Exact PRCK implementation

### Required numerical tolerances

- Affine forward/inverse synthetic round trip: <= 0.25 original-image pixel
- Metric parity: exact numerator and denominator agreement with repository fixtures
- Crop containment: 100% of visible targets inside generated crops

### Integration tests

- One image through segmentation, matching, crop generation, model inference, inverse transform, and metric evaluation
- CPU smoke training
- CUDA forward/backward test
- AMP test
- Checkpoint save/resume
- Deterministic evaluation repeat

### Tiny-set overfit gate

The model must nearly memorize 16-32 tooth crops before full training. Failure blocks five-fold training and triggers investigation of transforms, heatmaps, visibility, decoding, or loss.

## 16. Reproducibility and Project Structure

```text
periovis/
├── configs/
├── docs/
├── scripts/
├── src/periovis/
│   ├── data/
│   ├── geometry/
│   ├── segmentation/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── visualization/
│   └── utils/
├── tests/
├── experiments/
└── outputs/
```

Each experiment stores:

- immutable resolved configuration
- Git commit
- environment lock file
- input manifest hashes
- logs
- checkpoints
- raw predictions
- metrics
- figures

## 17. Error Handling

- Missing image-label pairs cause validation failure.
- Malformed annotation rows identify file and row number.
- Out-of-range normalized coordinates cause validation failure unless explicitly accepted as a documented source anomaly.
- Empty segmentation predictions produce a recorded failure state.
- NaN loss stops training and writes a diagnostic checkpoint.
- Evaluation refuses to run if prediction and manifest versions differ.

## 18. Acceptance Criteria

The first implementation milestone is accepted when:

1. The supplied sample dataset validates.
2. The uploaded segmentation weights load on CPU and CUDA.
3. Visual QC confirms correct mask matching, orientation, crop context, and transformed landmarks.
4. Exact PRCK@0.05 parity tests pass.
5. Tiny-set overfit passes.
6. HRNet-W32 and W48 each complete one fold and export reproducible metrics.
7. Full five-fold, holdout, and external commands are available and documented.

Scientific success is measured by improvement over the published strict PRCK baseline, not by an engineering promise of 0.90.

## 19. Known Risks

- Small dataset may make HRNet-W48 overfit.
- Segmentation model was trained in a potentially different domain and may yield unreliable mask orientation.
- The supplied rotation annotations may contain their own noise.
- PRCK@0.05 may be close to inter-examiner variability.
- Root-reference definitions differ by tooth class.
- Full native-Windows reproducibility requires careful dependency pinning.

Mitigations include W32/W48 comparison, visual QC, full-coverage reporting, inter-examiner analysis where possible, strict split auditing, and isolated ablations.

## 20. Final Design Decision

Proceed with a standalone pure-PyTorch Windows project using ground-truth tooth boxes for the primary keypoint task, segmentation-derived oriented periodontal crops, internal seven-landmark HRNet prediction, exact paper PRCK@0.05 evaluation, supplied five-fold validation, and locked holdout/external testing. Multi-task anatomical learning is a later controlled ablation rather than part of the initial model.
