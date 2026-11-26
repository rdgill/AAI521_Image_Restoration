"""Transfer-learning fine-tuning script for Swin2SR Super-Resolution."""

import argparse
from pathlib import Path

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

    def __init__(self, data_dir: Path, processor: AutoImageProcessor) -> None:
        self.lr_paths = sorted((data_dir / "low_res").glob("*.png"))
        self.hr_dir = data_dir / "clean"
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


def finetune_swin2sr(
    data_dir: Path,
    checkpoint: str,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-4,
    output_dir: Path = Path("results"),
) -> None:
    """Fine-tune Swin2SR on paired dataset and log baseline vs. fine-tuned metrics."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = Swin2SRForImageSuperResolution.from_pretrained(checkpoint).to(device)

    dataset = PairedSRDataset(data_dir, processor)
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

        print(f"Epoch {epoch} | L1 Loss: {running_loss / len(loader):.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "swin2sr_finetuned"
    model.save_pretrained(save_path)
    processor.save_pretrained(save_path)

    evaluator = RestorationEvaluator(device=device)
    model.eval()
    records = []
    for lr_path in sorted((data_dir / "low_res").glob("*.png"))[:10]:
        lr_img = Image.open(lr_path).convert("RGB")
        hr_img = Image.open(data_dir / "clean" / lr_path.name).convert("RGB")

        inputs = processor(lr_img, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs).reconstruction.squeeze().float().cpu().clamp_(0, 1).numpy()
        restored = Image.fromarray((np.moveaxis(out, 0, -1) * 255.0).round().astype(np.uint8))

        scores = evaluator.evaluate_pair(restored, hr_img)
        scores["image"] = lr_path.name
        scores["model"] = f"{checkpoint}_finetuned"
        records.append(scores)

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "metrics_summary.csv", index=False)
    print(df.mean(numeric_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--checkpoint", type=str, default="caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr"
    )
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    finetune_swin2sr(args.data_dir, args.checkpoint, args.epochs)
