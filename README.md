# PerioVis

PerioVis is a native-Windows research pipeline for strict periodontal landmark localization on periapical radiographs. It preserves the paper's supplied folds, uses the released YOLOv8 tooth-segmentation model for orientation, predicts seven internal landmarks with HRNet-W32/W48, and reports six clinically required landmarks using paper-compatible PRCK@0.05.

## Windows environment

Use Python 3.11 on the RTX 3090 workstation.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-windows.txt
python -m pip install -e .
```

Set the segmentation weights and run the complete smoke suite:

```powershell
$env:PERIOVIS_SEG_WEIGHTS = "C:\path\to\best.pt"
powershell -ExecutionPolicy Bypass -File scripts\run_smoke_tests.ps1
```

The smoke suite records Python, PyTorch, CUDA, GPU, and Ultralytics versions and verifies unit, integration, CUDA, AMP, and deterministic-evaluation behavior.

## Core workflow

```powershell
python scripts\build_manifest.py --config configs\hrnet_w32.yaml --output outputs\manifest.csv
python scripts\validate_dataset.py --manifest outputs\manifest.csv
python scripts\preprocess_crops.py --config configs\hrnet_w32.yaml --fold 0 --split train --mode A --qc
python scripts\preprocess_crops.py --config configs\hrnet_w32.yaml --fold 0 --split val --mode A --qc
python scripts\train_fold.py --config configs\hrnet_w32.yaml --fold 0 --mode A
python scripts\evaluate_fold.py --config configs\hrnet_w32.yaml --fold 0 --checkpoint outputs\...\best_prck005.pt --mode A
```

With `pretrained: true`, timm downloads ImageNet HRNet weights when necessary. For an offline or fully pinned run, set `PERIOVIS_HRNET_W32_WEIGHTS` or `PERIOVIS_HRNET_W48_WEIGHTS` to a local timm-compatible checkpoint. The RGB stem is converted to one grayscale channel by averaging its three input-channel weights.

### Evaluation modes

- **Mode A:** ground-truth tooth box, supplied rotation, and a single roots-down crop. This isolates the landmark model and is the primary upper-bound experiment.
- **Mode B:** ground-truth tooth box, segmentation-derived rotation, and dual-polarity selection during validation/evaluation. Training keeps one roots-down crop per tooth.

Both modes preserve failed preprocessing cases in the full-coverage PRCK denominator. Images are percentile-windowed per crop and then normalized with the fixed values recorded in the configuration and run metadata.

## One-fold acceptance

Before full five-fold training, complete fold 0 with W32, run the CUDA tiny-overfit gate, evaluate the validation set, and package the run:

```powershell
python scripts\package_run.py --run-dir outputs\runs\f0\mode_A\w32
```

The packager refuses incomplete runs and excludes source radiographs and generated crop images.

## Locked five-fold and final evaluation

Run the five supplied folds sequentially. The script stops on the first non-zero exit code, writes a resolved `locked.yaml`, hashes it, evaluates every fold, aggregates fold-level and pooled PRCK counts separately, and writes `run_index.json`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_five_folds.ps1 `
  -Config configs\hrnet_w32.yaml -Mode B
```

Prepare the untouched partitions only after the model/configuration is locked:

```powershell
python scripts\preprocess_crops.py --config outputs\hrnet_w32\locked.yaml --partition holdout --mode B
python scripts\preprocess_crops.py --config outputs\hrnet_w32\locked.yaml --partition external --mode B
```

Evaluate the five-model ensemble. Both commands refuse a run index or checkpoint whose resolved configuration hash differs from the locked configuration.

```powershell
python scripts\evaluate_holdout.py --config outputs\hrnet_w32\locked.yaml `
  --run-index outputs\hrnet_w32\run_index.json --mode B
python scripts\evaluate_external.py --config outputs\hrnet_w32\locked.yaml `
  --run-index outputs\hrnet_w32\run_index.json --mode B
```

`five_fold_aggregate.json` labels the equal-fold macro distribution separately from pooled PRCK, which is computed only by summing correct-landmark numerators and visible-landmark denominators.
