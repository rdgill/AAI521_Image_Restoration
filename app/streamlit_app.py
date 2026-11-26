"""Unified AI Historical Photo Restoration Studio — Streamlit Web Interface."""

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.metrics import RestorationEvaluator
from src.models import UnifiedRestorationStudio

st.set_page_config(page_title="Unified AI Photo Restoration Studio", layout="wide")
st.title("Unified AI Historical Photo Restoration Studio")
st.caption("AAI-521 Final Project (Team 5) — Inpainting | Denoising | Colorization | 4x Super-Resolution")


@st.cache_resource
def load_studio(sr_ckpt: str) -> UnifiedRestorationStudio:
    return UnifiedRestorationStudio(sr_checkpoint=sr_ckpt)


@st.cache_resource
def load_evaluator() -> RestorationEvaluator:
    return RestorationEvaluator()


with st.sidebar:
    st.header("Pipeline Configuration")
    sr_variant = st.selectbox(
        "Swin2SR Checkpoint",
        [
            "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
            "caidas/swin2SR-classical-sr-x4-64",
        ],
    )
    st.subheader("Active Restoration Stages")
    use_inpaint = st.checkbox("1. Image Inpainting (Tear/Scratch Removal)", value=False)
    use_denoise = st.checkbox("2. Image Denoising (Grain Reduction)", value=True)
    use_colorize = st.checkbox("3. Image Colorization (B&W Restoration)", value=False)
    use_sr = st.checkbox("4. 4x Image Super-Resolution (Swin2SR)", value=True)

uploaded_file = st.file_uploader("Upload Degraded / Archival Photo", type=["png", "jpg", "jpeg"])
mask_file = st.file_uploader(
    "Optional Binary Damage Mask (White = Inpaint Region)", type=["png", "jpg", "jpeg"]
)
gt_file = st.file_uploader(
    "Optional Clean Ground Truth (for PSNR / SSIM / LPIPS Evaluation)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    input_image = Image.open(uploaded_file).convert("RGB")
    mask_image = Image.open(mask_file).convert("L") if mask_file else None

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Degraded Input")
        st.image(input_image, use_container_width=True)
        st.caption(f"Resolution: {input_image.size[0]} x {input_image.size[1]} px")

    if st.button("Run Restoration Pipeline", type="primary"):
        with st.spinner("Running Generative & Transformer Restoration Pipeline..."):
            studio = load_studio(sr_variant)
            restored_image = studio.run_pipeline(
                image=input_image,
                mask=mask_image,
                do_inpaint=use_inpaint,
                do_denoise=use_denoise,
                do_colorize=use_colorize,
                do_sr=use_sr,
            )

        with col2:
            st.subheader("Restored Output")
            st.image(restored_image, use_container_width=True)
            st.caption(f"Output Resolution: {restored_image.size[0]} x {restored_image.size[1]} px")

        if gt_file is not None:
            gt_image = Image.open(gt_file).convert("RGB")
            scores = load_evaluator().evaluate_pair(restored_image, gt_image)
            m1, m2, m3 = st.columns(3)
            m1.metric("PSNR (dB) ↑", f"{scores['PSNR']:.2f}")
            m2.metric("SSIM ↑", f"{scores['SSIM']:.4f}")
            m3.metric("LPIPS ↓", f"{scores['LPIPS']:.4f}")
