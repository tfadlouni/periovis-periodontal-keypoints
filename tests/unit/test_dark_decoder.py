import torch

from periovis.models.decoding import decode_argmax, decode_dark


def test_dark_decoder_recovers_subpixel_gaussian_center() -> None:
    true_xy = torch.tensor([31.35, 42.70], dtype=torch.float64)
    y, x = torch.meshgrid(
        torch.arange(64, dtype=torch.float64),
        torch.arange(64, dtype=torch.float64),
        indexing="ij",
    )
    heatmap = torch.exp(-((x - true_xy[0]) ** 2 + (y - true_xy[1]) ** 2) / (2 * 2.0**2))
    heatmaps = heatmap[None, None].float()
    raw = decode_argmax(heatmaps)[0, 0]
    dark = decode_dark(heatmaps)[0, 0]
    raw_error = torch.linalg.vector_norm(raw - true_xy.float())
    dark_error = torch.linalg.vector_norm(dark - true_xy.float())
    assert dark_error < raw_error
    assert dark_error < 0.15
