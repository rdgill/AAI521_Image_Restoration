"""Quantitative evaluation metrics (PSNR, SSIM, LPIPS) for image restoration."""

from typing import Dict, Optional

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


class RestorationEvaluator:
    """Computes full-reference image quality metrics between restored and ground-truth images."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()

    @staticmethod
    def _to_lpips_tensor(img: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(img).float() / 127.5 - 1.0
        return tensor.permute(2, 0, 1).unsqueeze(0)

    def evaluate_pair(self, restored: Image.Image, target: Image.Image) -> Dict[str, float]:
        """Return PSNR (dB), SSIM, and LPIPS perceptual distance for a single image pair."""
        if restored.size != target.size:
            restored = restored.resize(target.size, Image.Resampling.BICUBIC)

        pred_np = np.array(restored.convert("RGB"))
        gt_np = np.array(target.convert("RGB"))

        psnr_val = float(peak_signal_noise_ratio(gt_np, pred_np, data_range=255))
        ssim_val = float(structural_similarity(gt_np, pred_np, channel_axis=-1, data_range=255))

        with torch.no_grad():
            t_pred = self._to_lpips_tensor(pred_np).to(self.device)
            t_gt = self._to_lpips_tensor(gt_np).to(self.device)
            lpips_val = float(self.lpips_fn(t_pred, t_gt).item())

        return {
            "PSNR": round(psnr_val, 4),
            "SSIM": round(ssim_val, 4),
            "LPIPS": round(lpips_val, 4),
        }
