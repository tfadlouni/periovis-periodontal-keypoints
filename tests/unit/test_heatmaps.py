import torch

from periovis.models.heatmaps import generate_gaussian_heatmaps


def test_visible_integer_target_peaks_at_expected_cell() -> None:
    points = torch.tensor([[10.0, 20.0], [5.0, 5.0]])
    visibility = torch.tensor([2.0, 0.0])
    heatmaps, weights = generate_gaussian_heatmaps(points, visibility, size=64, sigma=2.0)
    peak = torch.nonzero(heatmaps[0] == heatmaps[0].max(), as_tuple=False)[0]
    assert peak.tolist() == [20, 10]
    assert weights.tolist() == [1.0, 0.0]
    assert torch.count_nonzero(heatmaps[1]) == 0
