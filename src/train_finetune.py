"""Transfer-learning fine-tuning and baseline benchmarking script for Swin2SR."""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, Swin2SRForImageSuperResolution

from src.metrics import RestorationEvaluator


class PairedSRDataset(Dataset):
    """Paired low-resolution and high-resolution dataset loader."""

    def __init__(self, lr_paths: List[Path], hr_dir: Path, processor: AutoImageProcessor) -> None:
        self.lr_paths = lr_paths
        self.hr_dir = hr_dir
        self.processor = processor

    def __len__(self) -> int:
        return len(self.lr_paths)

    def __getitem__(self, idx: int):
        lr_path = self.lr_paths[idx]
        hr_path = self.hr_dir / lr_path.name

        lr_img = Image.open(lr_path).convert("RGB")
        hr_img = Image.open(hr_path).convert("RGB")

        pixel_values = self.processor(lr_img, return_tensors="pt").pixel_values.squeeze(0)
        hr_tensor = torch.from_numpy(np.array(hr_img)).float().permute(2, 0, 1) / 255.0
        return pixel_values, hr_tensor, lr_path.name


def evaluate_sr_model(
    model: Swin2SRForImageSuperResolution,
    processor: AutoImageProcessor,
    eval_paths: List[Path],
    hr_dir: Path,
    evaluator: RestorationEvaluator,
    device: str,
    tag: str,
) -> pd.DataFrame:
    """Run inference on held-out test images and return PSNR/SSIM/LPIPS records."""
    model.eval()
    records = []
    for lr_path in eval_paths:
        lr_img = Image.open(lr_path).convert("RGB")
        hr_img = Image.open(hr_dir / lr_path.name).convert("RGB")

        inputs = processor(lr_img, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs).reconstruction.squeeze().float().cpu().clamp_(0, 1).numpy()
        restored = Image.fromarray((np.moveaxis(out, 0, -1) * 255.0).round().astype(np.uint8))

        scores = evaluator.evaluate_pair(restored, hr_img)
        scores["image"] = lr_path.name
        scores["stage"] = tag
        records.append(scores)
    return pd.DataFrame(records)


def finetune_swin2sr(
    data_dir: Path,
    checkpoint: str,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-4,
    output_dir: Path = Path("results"),
) -> None:
    """Evaluate zero-shot baseline, fine-tune Swin2SR, and log comparative metrics."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = Swin2SRForImageSuperResolution.from_pretrained(checkpoint).to(device)
    evaluator = RestorationEvaluator(device=device)

    all_lr = sorted((data_dir / "low_res").glob("*.png"))
    split_idx = max(1, int(0.8 * len(all_lr)))
    train_paths = all_lr[:split_idx]
    test_paths = all_lr[split_idx:] if split_idx < len(all_lr) else all_lr[-2:]

    print(f"Evaluating zero-shot baseline on {len(test_paths)} held-out test images...")
    df_baseline = evaluate_sr_model(
        model, processor, test_paths, data_dir / "clean", evaluator, device, f"{checkpoint} (Zero-Shot)"
    )

    dataset = PairedSRDataset(train_paths, data_dir / "clean", processor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for name, param in model.named_parameters():
        if "upsample" not in name and "conv_after_body" not in name:
            param.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.L1Loss()

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for pixel_values, hr_targets, _ in tqdm(loader, desc=f"Epoch {epoch}/{epochs}"):
            pixel_values = pixel_values.to(device)
            hr_targets = hr_targets.to(device)

            optimizer.zero_grad()
            preds = model(pixel_values=pixel_values).reconstruction
            preds = preds[:, :, : hr_targets.shape[2], : hr_targets.shape[3]]
            loss = criterion(preds, hr_targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch} | Train L1 Loss: {running_loss / len(loader):.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "swin2sr_finetuned"
    model.save_pretrained(save_path)
    processor.save_pretrained(save_path)

    print(f"Evaluating fine-tuned model on {len(test_paths)} held-out test images...")
    df_finetuned = evaluate_sr_model(
        model, processor, test_paths, data_dir / "clean", evaluator, device, f"{checkpoint} (Fine-Tuned)"
    )

    df_all = pd.concat([df_baseline, df_finetuned], ignore_index=True)
    df_all.to_csv(output_dir / "metrics_summary.csv", index=False)
    print("
Summary Comparison (Mean Metrics):")
    print(df_all.groupby("stage")[["PSNR", "SSIM", "LPIPS"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--checkpoint", type=str, default="caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr"
    )
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    finetune_swin2sr(args.data_dir, args.checkpoint, args.epochs)
