import torch
from torch import nn

from periovis.training.checkpoint import load_checkpoint, save_checkpoint


def make_model_optimizer():
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    return model, optimizer, scheduler


def test_checkpoint_round_trip_restores_tensors_and_metadata(tmp_path) -> None:
    model, optimizer, scheduler = make_model_optimizer()
    x = torch.ones(2, 3)
    model(x).sum().backward()
    optimizer.step()
    scheduler.step()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        epoch=2,
        global_step=7,
        best_metric=0.42,
        resolved_config={"model": "tiny"},
        manifest_hash="abc",
    )

    restored_model, restored_optimizer, restored_scheduler = make_model_optimizer()
    metadata = load_checkpoint(
        path,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        scaler=None,
        map_location="cpu",
    )
    for expected, actual in zip(model.state_dict().values(), restored_model.state_dict().values(), strict=True):
        torch.testing.assert_close(expected, actual)
    assert metadata.epoch == 2
    assert metadata.global_step == 7
    assert metadata.best_metric == 0.42
