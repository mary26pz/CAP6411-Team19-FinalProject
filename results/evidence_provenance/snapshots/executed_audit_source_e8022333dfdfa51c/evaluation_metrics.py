"""Lightweight OSEDiff/PyIQA 0.1.10 PSNR/SSIM specialization.

Adapted from IQA-Toolbox-Python by Chaofeng Chen; PSNR/SSIM modified
upstream by Jiadi Mo, color conversions modified by Chaofeng Chen,
original PIQ and IQA-optimization authors credited in archived sources.
This adapted module is CC BY-NC-SA 4.0, as is the upstream PyIQA source.
See docs/metric_sources/pyiqa_0.1.10_LICENSE and docs/evaluation_protocol.md.
Changes: RGB/YCBCR-only specialization, no registry/framework imports,
fixed OSEDiff options, CPU-only metrics, combined public entry point.
"""
import numpy as np
import torch
import torch.nn.functional as F


def rgb_tensor(pixels):
    """Saved uint8 RGB pixels -> float32 NCHW [0,1], without resizing."""
    assert pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[2] == 3
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def ycbcr_y(x):
    # Retain upstream full matmul and float32 operation order, not a new
    # grayscale conversion or a 255-range integer input approximation.
    weights = torch.tensor([[65.481, -37.797, 112.0],
                            [128.553, -74.203, -93.786],
                            [24.966, 112.0, -18.214]]).to(x)
    bias = torch.tensor([16, 128, 128]).view(1, 3, 1, 1).to(x)
    return ((torch.matmul(x.permute(0, 2, 3, 1), weights)
             .permute(0, 3, 1, 2) + bias) / 255.0)[:, [0]]


def gaussian_window():
    y, x = np.ogrid[-5:6, -5:6]
    h = np.exp(-(x*x + y*y) / (2.0 * 1.5 * 1.5))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    h /= h.sum()
    # Upstream fspecial creates float32 taps before conversion to float64.
    return torch.from_numpy(h).float().reshape(1, 1, 11, 11).double()


@torch.inference_mode()
def quality_metrics(prediction, reference):
    x, y = rgb_tensor(prediction), rgb_tensor(reference)
    assert x.shape == y.shape and min(x.shape[-2:]) >= 11
    x, y = ycbcr_y(x), ycbcr_y(y)
    mse = torch.mean((x - y)**2, dim=[1, 2, 3])
    psnr = (10 * torch.log10(1.0 / (mse + 1e-8))).item()
    # Exact PyIQA preprocessing: rounded 255-range luminance, then float64.
    x, y = (x * 255).round().double(), (y * 255).round().double()
    win = gaussian_window()
    filt = lambda v: F.conv2d(v, win, stride=1, padding=0)
    mu1, mu2 = filt(x), filt(y)
    mu1_sq, mu2_sq, mu12 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1, sigma2 = filt(x*x) - mu1_sq, filt(y*y) - mu2_sq
    sigma12 = filt(x*y) - mu12
    c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
    cs = F.relu((2 * sigma12 + c2) / (sigma1 + sigma2 + c2))
    ssim = (((2 * mu12 + c1) / (mu1_sq + mu2_sq + c1)) * cs).mean().item()
    assert np.isfinite(psnr) and 0 <= psnr <= 80.0001
    assert np.isfinite(ssim) and 0 <= ssim <= 1.000001
    return {'psnr_y_db': psnr, 'ssim_y': ssim, 'lpips': None}
