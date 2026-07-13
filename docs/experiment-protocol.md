# PerioVis Experiment Protocol

## Primary endpoint

The primary endpoint is full-coverage PRCK@0.05 for the six reported landmarks. The threshold is computed per radiograph as 0.05 times the diagonal formed from the mean ground-truth tooth-box width and mean ground-truth tooth-box height. The comparison uses strict inequality.

## Data partitions

The five supplied folds are preserved exactly. Hyperparameters and model selection use fold validation sets only. The holdout and external sets remain locked until architecture and preprocessing choices are frozen.

## Required sequence

1. Validate image-label pairing and split duplication.
2. Generate train and validation crops with segmentation-derived orientation.
3. Pass affine, crop-containment, segmentation-weight, and tiny-overfit gates.
4. Train W32 and W48 under identical folds and evaluation code.
5. Select checkpoints solely by validation PRCK@0.05.
6. Freeze the selected resolved configuration and its SHA-256.
7. Evaluate holdout and external sets without tuning.

## Required ablations

- supplied rotation versus segmentation-derived dual polarity;
- W32 versus W48;
- raw argmax versus DARK decoding;
- matched-only versus full-coverage metrics.

## Reporting

Report fold mean and standard deviation, pooled numerator and denominator, per-landmark PRCK, NME, pixel-error summaries, preprocessing coverage, failure categories, and exact software/hardware versions.
