from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from periovis.utils.hashing import sha256_file

REQUIRED_ARTIFACTS = (
    "resolved_config.yaml",
    "manifest.sha256",
    "metrics.json",
    "predictions.parquet",
    "environment.txt",
    "git_commit.txt",
)
_PROTECTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}


def package_run(run_dir: Path, destination: Path | None = None) -> Path:
    source = Path(run_dir).resolve()
    for required in REQUIRED_ARTIFACTS:
        path = source / required
        if not path.is_file():
            raise FileNotFoundError(f"missing required run artifact: {required}")
    target = (
        Path(destination).resolve()
        if destination is not None
        else source.parent / f"{source.name}_package"
    )
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    copied: list[Path] = []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if path.suffix.lower() in _PROTECTED_EXTENSIONS:
            continue
        if any(part.lower() in {"crops", "radiographs", "images"} for part in relative.parts):
            continue
        destination_path = target / relative
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination_path)
        copied.append(destination_path)

    manifest_lines = [
        f"{sha256_file(path)}  {path.relative_to(target).as_posix()}"
        for path in sorted(copied)
    ]
    (target / "package_manifest.sha256").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8"
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    try:
        output = package_run(args.run_dir, args.destination)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
