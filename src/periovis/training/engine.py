from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:

    class SummaryWriter:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            pass

        def add_scalar(self, *args, **kwargs) -> None:
            pass

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass


from periovis.training.checkpoint import save_checkpoint


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    epochs: int = 150
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_accumulation: int = 1
    gradient_clip_norm: float = 5.0
    amp: bool = True
    warmup_epochs: int = 5
    output_dir: Path = Path("outputs/run")
    manifest_hash: str = ""
    resolved_config: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    epochs_completed: int
    global_step: int
    best_prck005: float
    last_loss: float


def weighted_heatmap_mse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if predictions.shape != targets.shape:
        raise ValueError("prediction and target heatmaps must have identical shape")
    if weights.shape != predictions.shape[:2]:
        raise ValueError("target weights must have shape (N,K)")
    per_keypoint = (predictions - targets).square().mean(dim=(-1, -2))
    denominator = weights.sum().clamp_min(1.0)
    return (per_keypoint * weights).sum() / denominator


class Trainer:
    def __init__(
        self,
        *,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        config: TrainerConfig,
        device: torch.device,
        validation_fn: (
            Callable[[nn.Module, DataLoader, torch.device], float] | None
        ) = None,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.validation_fn = validation_fn
        self.optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        total_epochs = max(1, config.epochs - config.warmup_epochs)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_epochs
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=config.amp and device.type == "cuda"
        )
        self.global_step = 0
        self.best_metric = float("-inf")
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

    def _set_learning_rate_for_warmup(self, epoch: int) -> None:
        if self.config.warmup_epochs <= 0 or epoch >= self.config.warmup_epochs:
            return
        factor = (epoch + 1) / self.config.warmup_epochs
        for group in self.optimizer.param_groups:
            group["lr"] = self.config.learning_rate * factor

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        dataset = getattr(self.train_loader, "dataset", None)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        self._set_learning_rate_for_warmup(epoch)
        self.optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batch_count = 0
        accumulation = max(1, self.config.gradient_accumulation)
        for batch_index, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["heatmaps"].to(self.device, non_blocking=True)
            weights = batch["target_weights"].to(self.device, non_blocking=True)
            with torch.autocast(
                device_type=self.device.type,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                predictions = self.model(images)
                loss = weighted_heatmap_mse(predictions, targets, weights)
                scaled_loss = loss / accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite training loss at batch {batch_index}: {loss.item()}"
                )
            self.scaler.scale(scaled_loss).backward()
            should_step = (
                batch_index + 1
            ) % accumulation == 0 or batch_index + 1 == len(self.train_loader)
            if should_step:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.gradient_clip_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
            running_loss += float(loss.detach().cpu())
            batch_count += 1
        average = running_loss / max(1, batch_count)
        self.writer.add_scalar("train/loss", average, epoch)
        return average

    def _validate(self) -> float:
        if self.val_loader is None or self.validation_fn is None:
            return float("nan")
        return float(self.validation_fn(self.model, self.val_loader, self.device))

    def _checkpoint(self, name: str, epoch: int) -> None:
        save_checkpoint(
            self.output_dir / name,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=epoch,
            global_step=self.global_step,
            best_metric=self.best_metric,
            resolved_config=self.config.resolved_config or asdict(self.config),
            manifest_hash=self.config.manifest_hash,
        )

    def fit(self) -> TrainingSummary:
        last_loss = float("nan")
        for epoch in range(self.config.epochs):
            last_loss = self.train_one_epoch(epoch)
            metric = self._validate()
            if torch.isfinite(torch.tensor(metric)):
                self.writer.add_scalar("val/prck005", metric, epoch)
                if metric > self.best_metric:
                    self.best_metric = metric
                    self._checkpoint("best_prck005.pt", epoch)
            self._checkpoint("last.pt", epoch)
            if epoch >= self.config.warmup_epochs:
                self.scheduler.step()
        self.writer.flush()
        self.writer.close()
        return TrainingSummary(
            epochs_completed=self.config.epochs,
            global_step=self.global_step,
            best_prck005=self.best_metric,
            last_loss=last_loss,
        )


@torch.no_grad()
def evaluate_loader_prck(
    model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.05
) -> float:
    from collections import defaultdict
    import numpy as np
    from periovis.constants import reported_keypoint_indices
    from periovis.evaluation.metrics import paper_prck
    from periovis.geometry.affine import transform_points
    from periovis.models.decoding import decode_dark

    model.eval()
    grouped: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: {"pred": [], "target": [], "box": [], "visibility": []}
    )
    for batch in loader:
        images = batch["image"].to(device)
        heatmaps = model(images)
        crop_points = decode_dark(heatmaps).cpu().numpy()
        crop_points *= images.shape[-1] / heatmaps.shape[-1]
        targets = batch["keypoints_original"].cpu().numpy()
        visibility = batch["visibility"].cpu().numpy()
        inverses = batch["inverse"].cpu().numpy()
        boxes = batch["image_box_xywh_original"].cpu().numpy()
        source_images = batch["source_image"]
        class_ids = batch["class_id"].cpu().numpy()
        for index, source in enumerate(source_images):
            indices = np.asarray(
                reported_keypoint_indices(int(class_ids[index])), dtype=np.int64
            )
            prediction_original = transform_points(crop_points[index], inverses[index])
            group = grouped[str(source)]
            group["pred"].append(prediction_original[indices])
            group["target"].append(targets[index][indices])
            group["box"].append(boxes[index])
            group["visibility"].append(visibility[index][indices])
    predictions, targets, boxes, visibility = [], [], [], []
    for group in grouped.values():
        predictions.append(np.stack(group["pred"]))
        targets.append(np.stack(group["target"]))
        boxes.append(np.stack(group["box"]))
        visibility.append(np.stack(group["visibility"]))
    return paper_prck(
        predictions, targets, boxes, visibility, threshold=threshold
    ).overall


def tiny_overfit_gate(
    trainer: Trainer,
    *,
    max_epochs: int = 300,
    required_loss_reduction: float = 0.95,
    required_prck005: float = 0.98,
) -> tuple[bool, float, float, float]:
    initial = trainer.train_one_epoch(0)
    final = initial
    prck = trainer._validate()
    for epoch in range(1, max_epochs):
        final = trainer.train_one_epoch(epoch)
        prck = trainer._validate()
        reduction = 1.0 - final / max(initial, 1e-12)
        if reduction >= required_loss_reduction and prck >= required_prck005:
            break
    reduction = 1.0 - final / max(initial, 1e-12)
    passed = reduction >= required_loss_reduction and prck >= required_prck005
    return passed, initial, final, prck
