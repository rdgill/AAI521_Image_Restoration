# Unified AI Historical Photo Restoration Studio (AAI-521 Final Project — Team 5)

**University of San Diego — Shiley-Marcos School of Engineering (MS in Applied Artificial Intelligence)**  
**Team Members:** Ravdeep Singh Gill, Manish Nair, Vishakha Sharma

## Overview
An end-to-end Generative AI image restoration system designed to repair archival, damaged, and low-resolution photographs using pre-trained and fine-tuned Hugging Face models across four sequential restoration stages:
1. **Image Inpainting** — Seamlessly reconstructs torn, scratched, or missing image regions (`runwayml/stable-diffusion-inpainting`).
2. **Image Denoising** — Removes film grain, Gaussian, and Poisson sensor noise while preserving edge fidelity.
3. **Image Colorization** — Restores natural chromaticity to grayscale archival photography.
4. **Image Super-Resolution (4x)** — Recovers high-frequency spatial detail using `caidas/swin2SR-classical-sr-x4-64` and `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr`.

## Quickstart
```bash
pip install -r requirements.txt
python -m src.dataset_generator --input_dir data/raw --output_dir data/processed
python -m src.train_finetune --data_dir data/processed --epochs 3
streamlit run app/streamlit_app.py
```
