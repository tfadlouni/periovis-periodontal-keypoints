from __future__ import annotations

import argparse
import json
from pathlib import Path

from periovis.evaluation.aggregate import aggregate_fold_results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = [json.loads(path.read_text(encoding="utf-8")) for path in args.metrics]
    result = aggregate_fold_results(metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
