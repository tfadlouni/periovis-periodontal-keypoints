# Inline Verification Record — 2026-07-12

## Verified in this environment

- Full committed Python test suite with the uploaded segmentation weights:
  - Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q --disable-warnings --maxfail=1 --seg-weights=/mnt/data/best.pt`
  - Result: **67 passed, 3 skipped**.
- The skipped tests are explicitly CUDA-only:
  - W32 CUDA forward/backward.
  - CUDA AMP finite-loss/gradient check.
  - CUDA tiny-set overfit gate.
- `python -m compileall -q src scripts tests` completed successfully.
- `git diff --check` reported no whitespace errors.
- The uploaded `best.pt` loaded through Ultralytics 8.2.102 and produced original-resolution masks on real sample radiographs.
- Real-data Mode A preprocessing generated ground-truth-rotation crops and metadata.
- Real-data Mode B preprocessing generated segmentation-derived oriented crops, two evaluation polarities per successfully matched tooth, and QC sheets.
- A standard HRNet-W32 model completed real-image inference for both modes, inverse-mapped coordinates to the original radiograph, and exported metrics, CSV predictions, and QC overlays.

## Required on the Windows RTX 3090 workstation

Run:

```powershell
$env:PERIOVIS_SEG_WEIGHTS = "C:\path\to\best.pt"
powershell -ExecutionPolicy Bypass -File scripts\run_smoke_tests.ps1
```

This is required before full training because the current container has no CUDA device. The Windows smoke suite verifies CUDA discovery, W32 forward/backward, AMP, deterministic evaluation, and the tiny-set overfit gate.

## Interpretation

The source, CPU behavior, real-data preprocessing, segmentation integration, metric accounting, coordinate transforms, exports, and orchestration logic were exercised here. Full GPU training performance, RTX 3090 memory usage, and PRCK@0.05 model accuracy cannot be established until the Windows CUDA smoke gate and actual five-fold training are run.
