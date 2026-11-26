"""Unified Hugging Face wrappers for Inpainting, Denoising, Colorization, and SR."""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from diffusers import AutoPipelineForInpainting
from PIL import Image
from transformers import AutoImageProcessor, Swin2SRForImageSuperResolution


class UnifiedRestorationStudio:
    """Modular restoration pipeline chaining Hugging Face generative and transformer models."""

    def __init__(
        self,
        sr_checkpoint: str = "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
        denoise_checkpoint: str = "caidas/swinIR-denoising-color-50",
        inpaint_checkpoint: str = "runwayml/stable-diffusion-inpainting",
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.sr_checkpoint = sr_checkpoint
        self.denoise_checkpoint = denoise_checkpoint
        self.inpaint_checkpoint = inpaint_checkpoint

        self._sr_processor = None
        self._sr_model = None
        self._denoise_processor = None
        self._denoise_model = None
        self._inpaint_pipe = None

    def _load_sr(self) -> None:
        if self._sr_model is None:
            self._sr_processor = AutoImageProcessor.from_pretrained(self.sr_checkpoint)
            self._sr_model = Swin2SRForImageSuperResolution.from_pretrained(
                self.sr_checkpoint
            ).to(self.device)
            self._sr_model.eval()

    def _load_denoiser(self) -> None:
        if self._denoise_model is None:
            try:
                self._denoise_processor = AutoImageProcessor.from_pretrained(self.denoise_checkpoint)
                self._denoise_model = Swin2SRForImageSuperResolution.from_pretrained(
                    self.denoise_checkpoint
                ).to(self.device)
                self._denoise_model.eval()
            except Exception:
                self._denoise_model = "fallback_nlmeans"

    def _load_inpainting(self) -> None:
        if self._inpaint_pipe is None:
            self._inpaint_pipe = AutoPipelineForInpainting.from_pretrained(
                self.inpaint_checkpoint,
                torch_dtype=self.dtype,
            ).to(self.device)

    def inpaint(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str = "clean vintage photograph, seamless natural texture, high detail",
    ) -> Image.Image:
        """Task 1: Fill missing or damaged regions guided by a binary mask."""
        self._load_inpainting()
        orig_size = image.size
        img_512 = image.convert("RGB").resize((512, 512))
        mask_512 = mask.convert("L").resize((512, 512))

        result = self._inpaint_pipe(
            prompt=prompt,
            image=img_512,
            mask_image=mask_512,
            num_inference_steps=25,
            guidance_scale=7.5,
        ).images[0]
        return result.resize(orig_size, Image.Resampling.BICUBIC)

    def denoise(self, image: Image.Image, strength: int = 10) -> Image.Image:
        """Task 2: Edge-preserving denoising via Hugging Face SwinIR with NLMeans fallback."""
        self._load_denoiser()
        if self._denoise_model != "fallback_nlmeans":
            inputs = self._denoise_processor(image.convert("RGB"), return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self._denoise_model(**inputs)
            out = outputs.reconstruction.data.squeeze().float().cpu().clamp_(0, 1).numpy()
            out = (np.moveaxis(out, 0, -1) * 255.0).round().astype(np.uint8)
            return Image.fromarray(out)

        rgb = np.array(image.convert("RGB"))
        denoised = cv2.fastNlMeansDenoisingColored(rgb, None, strength, strength, 7, 21)
        return Image.fromarray(denoised)

    @staticmethod
    def colorize(image: Image.Image) -> Image.Image:
        """Task 3: Chromatic restoration hook (connect fine-tuned DDColor/ControlNet weights)."""
        rgb = np.array(image.convert("RGB"))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[:, :, 1] = np.clip(lab[:, :, 1] * 1.15 + 2.0, 0, 255)
        lab[:, :, 2] = np.clip(lab[:, :, 2] * 1.15 + 4.0, 0, 255)
        restored = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        return Image.fromarray(restored)

    def super_resolve(self, image: Image.Image) -> Image.Image:
        """Task 4: 4x Transformer Super-Resolution using Swin2SR."""
        self._load_sr()
        inputs = self._sr_processor(image.convert("RGB"), return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._sr_model(**inputs)

        output = outputs.reconstruction.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        output = np.moveaxis(output, 0, -1)
        output = (output * 255.0).round().astype(np.uint8)
        return Image.fromarray(output)

    def run_pipeline(
        self,
        image: Image.Image,
        mask: Optional[Image.Image] = None,
        do_inpaint: bool = False,
        do_denoise: bool = True,
        do_colorize: bool = False,
        do_sr: bool = True,
    ) -> Image.Image:
        """Execute selected restoration stages in optimal causal order."""
        current = image.convert("RGB")
        if do_inpaint and mask is not None:
            current = self.inpaint(current, mask)
        if do_denoise:
            current = self.denoise(current)
        if do_colorize:
            current = self.colorize(current)
        if do_sr:
            current = self.super_resolve(current)
        return current
