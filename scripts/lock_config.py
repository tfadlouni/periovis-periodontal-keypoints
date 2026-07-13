from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from periovis.config import load_config
from periovis.evaluation.aggregate import canonical_config_hash


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    payload = cfg.model_dump(mode="json")
    destination = args.destination or cfg.output_root / "locked.yaml"
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "locked_config": str(destination),
                "config_hash": canonical_config_hash(payload),
                "output_root": str(cfg.output_root),
                "model_variant": cfg.model.variant,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
