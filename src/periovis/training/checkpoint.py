from __future__ import annotations

import importlib.metadata
from functools import lru_cache
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from periovis.training.reproducibility import capture_rng_state, restore_rng_state


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    epoch: int
    global_step: int
    best_metric: float
    resolved_config: dict[str, Any]
    manifest_hash: str
    git_commit: str


@lru_cache(maxsize=1)
def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


@lru_cache(maxsize=1)
def _package_list() -> tuple[str, ...]:
    packages = sorted(
        f"{distribution.metadata['Name']}=={distribution.version}"
        for distribution in importlib.metadata.distributions()
        if distribution.metadata.get("Name")
    )
    return tuple(packages)


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    global_step: int,
    best_metric: float,
    resolved_config: dict[str, Any],
    manifest_hash: str,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_metric": float(best_metric),
        "rng_state": capture_rng_state(),
        "resolved_config": resolved_config,
        "manifest_hash": manifest_hash,
        "git_commit": _git_commit(),
        "packages": list(_package_list()),
        "torch_version": torch.__version__,
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any,
    scaler: Any,
    map_location: str | torch.device,
    restore_rng: bool = True,
) -> CheckpointMetadata:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if restore_rng and payload.get("rng_state") is not None:
        restore_rng_state(payload["rng_state"])
    return CheckpointMetadata(
        epoch=int(payload["epoch"]),
        global_step=int(payload["global_step"]),
        best_metric=float(payload["best_metric"]),
        resolved_config=dict(payload.get("resolved_config", {})),
        manifest_hash=str(payload.get("manifest_hash", "")),
        git_commit=str(payload.get("git_commit", "unknown")),
    )
