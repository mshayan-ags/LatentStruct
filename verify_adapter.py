#!/usr/bin/env python
"""verify_adapter.py - real-weight reload + inference verification of a saved
adapter (reviewer requirement: key-name resolution is not enough).

For a completed run's best/ dir:
  1. loads pytorch_lora_weights.safetensors via pipe.load_lora_weights (the
     exact README/AGENTS.md flow - tests the base_model.model. prefix fix)
  2. generates images from held-out test prompts + Canny maps
  3. verifies the adapter actually changes output vs a no-adapter pipeline
     (same prompt/seed/edges; if pixels are identical the LoRA is a no-op)

Usage
-----
  python verify_adapter.py --adapter-dir runs/D/best --out verify_D.png
  python verify_adapter.py --adapter-dir runs/D/best_ema --num 2
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET = "diffusers/controlnet-canny-sdxl-1.0"
NEGATIVE = "blurry, low quality, watermark, text artifacts"


def fit_image(img, res=512):
    w, h = img.size
    s = res / min(w, h)
    nw, nh = max(res, round(w * s)), max(res, round(h * s))
    img = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - res) // 2, (nh - res) // 2
    return img.crop((left, top, left + res, top + res))


def canny_control(img):
    import cv2
    gray = cv2.cvtColor(np.array(fit_image(img)), cv2.COLOR_RGB2GRAY)
    return Image.fromarray(cv2.Canny(gray, 100, 200)).convert("RGB")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--image", default="data/images/downtown_dubai_001.jpg")
    p.add_argument("--prompt", default="modern glass towers of Downtown Dubai under a blue sky")
    p.add_argument("--num", type=int, default=1)
    p.add_argument("--out", default="verify_adapter.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=30)
    opts = p.parse_args()

    from diffusers import (ControlNetModel, EulerDiscreteScheduler,
                           StableDiffusionXLControlNetPipeline)
    import importlib.metadata as md
    for pkg in ("torch", "diffusers", "peft", "accelerate", "transformers", "bitsandbytes"):
        try:
            print(f"  version {pkg} = {md.version(pkg)}")
        except Exception:
            pass

    device = torch.device(opts.device)
    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET, torch_dtype=torch.bfloat16).to(device)

    def make_pipe(mode):
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            SDXL, controlnet=controlnet, torch_dtype=torch.bfloat16,
            variant="fp16", use_safetensors=True).to(device)
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        if mode == "load_lora_weights":
            # README/AGENTS.md flow against the fixed diffusers-format export
            pipe.load_lora_weights(opts.adapter_dir,
                                   weight_name="pytorch_lora_weights.safetensors")
        elif mode == "peft":
            # the path evaluate_runs.py actually uses (DoRA-safe)
            from peft import PeftModel
            pipe.unet = PeftModel.from_pretrained(pipe.unet, opts.adapter_dir)
            pipe.unet.eval()
        return pipe

    control = canny_control(Image.open(os.path.join(_ROOT, opts.image)).convert("RGB"))
    results, diffs = {}, {}
    for tag, mode in (("no_adapter", None), ("diffusers", "load_lora_weights"),
                      ("peft", "peft")):
        pipe = make_pipe(mode)
        g = torch.Generator(device=device).manual_seed(1234)
        img = pipe(prompt=opts.prompt, negative_prompt=NEGATIVE, image=control,
                   height=512, width=512, num_inference_steps=opts.steps,
                   guidance_scale=5.0, controlnet_conditioning_scale=0.9,
                   generator=g).images[0].convert("RGB")
        results[tag] = img
        pipe = None
        torch.cuda.empty_cache()
        print(f"[{tag}] generated {img.size}")
    base = np.asarray(results["no_adapter"]).astype(np.float32)
    for tag in ("diffusers", "peft"):
        d = float(np.abs(np.asarray(results[tag]).astype(np.float32) - base).mean())
        diffs[tag] = d
        print(f"mean abs pixel diff {tag} vs no-adapter: {d:.2f}")
        assert d > 0.5, f"{tag} adapter had NO effect on generation - check the export"

    canvas = Image.new("RGB", (512 * 4, 512))
    canvas.paste(control, (0, 0))
    canvas.paste(results["no_adapter"], (512, 0))
    canvas.paste(results["diffusers"], (1024, 0))
    canvas.paste(results["peft"], (1536, 0))
    canvas.save(os.path.join(_ROOT, opts.out))
    print(f"saved {opts.out} (edge | no-adapter | diffusers-export | peft)")
    print(f"pixel diffs: {diffs}")
    print("VERIFY OK")


if __name__ == "__main__":
    main()
