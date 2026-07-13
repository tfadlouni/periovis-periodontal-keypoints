from __future__ import annotations

import argparse
from pathlib import Path

from periovis.config import load_config
from periovis.data.manifest import build_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = build_manifest(config.dataset_root)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False)
    print(f"wrote {len(manifest)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
