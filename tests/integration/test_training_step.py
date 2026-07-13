import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from periovis.training.engine import Trainer, TrainerConfig


class TinyDataset(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        image = torch.zeros(1, 32, 32)
        image[:, 8:24, 8:24] = 1.0
        heatmaps = torch.zeros(2, 8, 8)
        heatmaps[:, 4, 4] = 1.0
        return {
            "image": image,
            "heatmaps": heatmaps,
            "target_weights": torch.ones(2),
        }


class TinyModel(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 2, 3, stride=2, padding=1),
        )


def test_one_training_step_has_finite_loss_gradients_and_parameter_change(tmp_path) -> None:
    model = TinyModel()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    loader = DataLoader(TinyDataset(), batch_size=2)
    trainer = Trainer(
        model=model,
        train_loader=loader,
        val_loader=None,
        config=TrainerConfig(epochs=1, amp=False, output_dir=tmp_path),
        device=torch.device("cpu"),
    )
    loss = trainer.train_one_epoch(epoch=0)
    assert torch.isfinite(torch.tensor(loss))
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters(), strict=True)
    )
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
