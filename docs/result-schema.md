# Result Artifact Schema

Every packaged run must include:

- `resolved_config.yaml`: immutable configuration used by the run;
- `manifest.sha256`: hash of the source manifest;
- `metrics.json`: coverage, PRCK, NME, pixel errors, and rotation errors;
- `predictions.parquet`: one row per expected tooth-landmark pair;
- `environment.txt`: Python, PyTorch, CUDA, Ultralytics, GPU, and package versions;
- `git_commit.txt`: exact source commit;
- checkpoints and non-patient logs/figures when present.

Prediction rows contain source identifier, tooth index, tooth class, reported landmark index, internal source index, target and predicted original-image coordinates, visibility, status, selected polarity, and candidate polarity scores.

Source radiographs, generated crops, DICOM files, and patient-identifying paths are excluded from reproducibility packages. Only relative identifiers and cryptographic hashes are retained.
