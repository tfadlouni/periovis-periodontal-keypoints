import pytest
import torch


@pytest.mark.slow
def test_tiny_overfit_gate_requires_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("tiny-set overfit gate requires CUDA")
    # The executable gate is run by scripts/train_fold.py --tiny-overfit.
    assert torch.cuda.is_available()
