# Unified AI Historical Photo Restoration Studio (AAI-521 Final Project (Extra Credit)) — Team 5

**University of San Diego — Shiley-Marcos School of Engineering (MS in Applied Artificial Intelligence)**  
**Team Members:** Ravdeep Singh Gill, Manish Nair, Vishakha Sharma  
**Repository:** `https://github.com/rdgill/AAI521_Image_Restoration`

## Project Overview
An end-to-end Generative AI and Vision Transformer restoration studio designed to repair aged, physically damaged, grainy, grayscale, and low-resolution archival photographs. The system integrates pre-trained and fine-tuned Hugging Face models across four sequential restoration stages:
1. **Image Inpainting** — Seamlessly reconstructs torn, scratched, or missing regions (`runwayml/stable-diffusion-inpainting`).
2. **Image Denoising** — Removes film grain and additive Gaussian/Poisson noise while preserving structural edges (`caidas/swinIR-denoising-color-50` / DDPM).
3. **Image Colorization** — Restores natural chromaticity to monochrome archival photography.
4. **Image Super-Resolution (4x)** — Recovers high-frequency spatial detail comparing `caidas/swin2SR-classical-sr-x4-64` and `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr`.

## Repository Architecture
- `app/streamlit_app.py`: Interactive web studio allowing users to upload archival photos, apply damage masks, toggle restoration stages, and evaluate PSNR, SSIM, and LPIPS in real time.
- `src/dataset_generator.py`: Reproducible synthetic degradation pipeline generating paired `(degraded, ground_truth, mask)` datasets from high-resolution clean images (DIV2K / COCO / built-in sample fetcher).
- `src/models.py`: Modular Hugging Face inference wrappers for all four enhancement tasks executed in optimal causal order (`Inpaint -> Denoise -> Colorize -> 4x Super-Resolve`).
- `src/metrics.py`: Full-reference image quality evaluation suite computing PSNR (dB), SSIM, and AlexNet-based LPIPS perceptual distance.
- `src/train_finetune.py`: Transfer-learning fine-tuning pipeline with automated baseline vs. fine-tuned CSV benchmark logging.
- `notebooks/01_eda_and_degradation.ipynb`: Automated sample curation, paired dataset generation, pixel/channel EDA, and 6-panel degradation grid export.
- `notebooks/02_super_resolution.ipynb`: End-to-end Swin2SR (`classical` vs. `real-world`) zero-shot evaluation, transfer-learning fine-tuning, and visual comparison grid generation.
- `notebooks/03_denoising.ipynb`: SwinIR / DDPM denoising fine-tuning and PSNR/SSIM/LPIPS benchmarking.
- `notebooks/04_colorization.ipynb`: Archival grayscale-to-RGB colorization pipeline and perceptual evaluation.
- `notebooks/05_inpainting.ipynb`: Diffusion-based scratch/tear inpainting fine-tuning and masked region evaluation.

## Quickstart
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download sample HR images & generate paired degraded datasets
python -m src.dataset_generator --download_samples --num_samples 25 --output_dir data/processed

# 3. Fine-tune Swin2SR Super-Resolution & log baseline vs. fine-tuned metrics
python -m src.train_finetune --data_dir data/processed --epochs 3

# 4. Launch the Unified Restoration Studio Web App
streamlit run app/streamlit_app.py
```
