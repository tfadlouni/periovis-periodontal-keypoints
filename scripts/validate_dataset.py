from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from periovis.data.validation import validate_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = pd.read_csv(args.manifest)
        report = validate_manifest(manifest)
    except Exception as exc:
        print(f"ERROR: unable to validate manifest: {exc}")
        return 2
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")
    if report.ok:
        print(f"OK: validated {len(manifest)} manifest rows")
        return 0
    print(f"FAILED: {len(report.errors)} error(s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
