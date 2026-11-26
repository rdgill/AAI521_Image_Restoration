"""Paired synthetic degradation pipeline and sample image fetcher for historical restoration."""

import argparse
import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage import data as skdata
from tqdm import tqdm


def populate_builtin_samples(raw_dir: Path, max_samples: int = 20) -> None:
    """Populate data/raw with clean high-res RGB test images from scikit-image if empty."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in raw_dir.glob("*.*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if existing:
        print(f"Found {len(existing)} existing images in {raw_dir}.")
        return

    candidates = [
        ("astronaut", skdata.astronaut()),
        ("cat", skdata.cat()),
        ("coffee", skdata.coffee()),
        ("chelsea", skdata.chelsea()),
        ("hubble", skdata.hubble_deep_field()),
        ("immunohistochemistry", skdata.immunohistochemistry()),
        ("lily", skdata.lily()),
        ("rocket", skdata.rocket()),
        ("stereo_motorcycle", skdata.stereo_motorcycle()[0]),
        ("grass", skdata.grass()),
        ("gravel", skdata.gravel()),
        ("brick", skdata.brick()),
    ]
    saved = 0
    for name, arr in candidates[:max_samples]:
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
        Image.fromarray(arr.astype(np.uint8)).save(raw_dir / f"{name}.png")
        saved += 1
    print(f"Populated {saved} clean reference images in {raw_dir}.")


def add_gaussian_and_grain_noise(
    img: np.ndarray, sigma_range: Tuple[float, float] = (15.0, 45.0)
) -> np.ndarray:
    """Apply additive Gaussian and film-grain noise to an RGB uint8 image."""
    sigma = random.uniform(*sigma_range)
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def degrade_resolution(img: np.ndarray, scale: int = 4) -> np.ndarray:
    """Simulate real-world low-resolution degradation with Gaussian blur + JPEG artifacts."""
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (5, 5), sigmaX=1.2)
    lr = cv2.resize(
        blurred, (max(16, w // scale), max(16, h // scale)), interpolation=cv2.INTER_CUBIC
    )
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(45, 75)]
    _, enc = cv2.imencode(".jpg", cv2.cvtColor(lr, cv2.COLOR_RGB2BGR), encode_param)
    decoded_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)


def convert_to_grayscale_rgb(img: np.ndarray) -> np.ndarray:
    """Convert RGB image to 3-channel luminance grayscale."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def generate_scratch_mask(height: int, width: int, num_strokes: int = 6) -> np.ndarray:
    """Create a binary irregular scratch/tear mask (255 = damaged region)."""
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(num_strokes):
        points = [
            (random.randint(0, width - 1), random.randint(0, height - 1))
            for _ in range(random.randint(3, 6))
        ]
        stroke_width = random.randint(max(2, width // 64), max(6, width // 24))
        draw.line(points, fill=255, width=stroke_width)
    return np.array(mask)


def apply_inpainting_damage(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply sepia/parchment tear damage over masked pixels."""
    damaged = img.copy()
    damaged[mask > 127] = (240, 235, 225)
    return damaged


def build_paired_dataset(
    input_dir: Path,
    output_dir: Path,
    patch_size: int = 256,
    seed: int = 42,
) -> None:
    """Generate paired clean, noisy, low-res, grayscale, and damaged image sets."""
    random.seed(seed)
    np.random.seed(seed)

    subfolders = ["clean", "noisy", "low_res", "grayscale", "damaged", "masks"]
    for folder in subfolders:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.glob("*.*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No valid images found in {input_dir}. Run with --download_samples.")

    for idx, img_path in enumerate(tqdm(image_paths, desc="Generating paired dataset")):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        clean = cv2.resize(rgb, (patch_size, patch_size), interpolation=cv2.INTER_AREA)

        noisy = add_gaussian_and_grain_noise(clean)
        low_res = degrade_resolution(clean, scale=4)
        gray = convert_to_grayscale_rgb(clean)
        mask = generate_scratch_mask(patch_size, patch_size)
        damaged = apply_inpainting_damage(clean, mask)

        stem = f"sample_{idx:04d}.png"
        Image.fromarray(clean).save(output_dir / "clean" / stem)
        Image.fromarray(noisy).save(output_dir / "noisy" / stem)
        Image.fromarray(low_res).save(output_dir / "low_res" / stem)
        Image.fromarray(gray).save(output_dir / "grayscale" / stem)
        Image.fromarray(damaged).save(output_dir / "damaged" / stem)
        Image.fromarray(mask).save(output_dir / "masks" / stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paired image restoration datasets.")
    parser.add_argument("--input_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--download_samples", action="store_true")
    parser.add_argument("--num_samples", type=int, default=12)
    args = parser.parse_args()

    if args.download_samples:
        populate_builtin_samples(args.input_dir, max_samples=args.num_samples)
    build_paired_dataset(args.input_dir, args.output_dir, args.patch_size)
