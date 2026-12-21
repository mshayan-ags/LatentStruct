#!/usr/bin/env python
"""
SDXL + LoRA + Canny-ControlNet trainer for real-estate flyers (single GPU).

Rewrite of train_image_gen.py with the audit fixes applied.

Usage
-----
  python train_image_gen.py --save_ema
  python train_image_gen.py --resume_from latest --save_ema

Notes
-----
* Latents and text embeddings are computed ONCE and cached (no geometric
  augmentation, so caching is exact). The VAE encoder and both text encoders are
  then freed from the GPU.
* `max_train_steps` / `--checkpointing_steps` count OPTIMIZER updates
  (micro-batches x grad accumulation), not micro-batches.
* Old checkpoints from the previous script are NOT compatible (different VAE
  scaling, text conditioning and LoRA layout). Start fresh.
"""
import os

# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import hashlib
import json
import random
import re
import shutil
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import set_seed
from bitsandbytes.optim import AdamW8bit
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLControlNetPipeline,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from torch_ema import ExponentialMovingAverage
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from load_config import load_config
from log_to_mongo import log_training_run

# Emoji / non-ASCII output crashes some Windows consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET = {
    "canny": "diffusers/controlnet-canny-sdxl-1.0",
    "depth": "diffusers/controlnet-depth-sdxl-1.0",
}

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--resize_mode", choices=["crop", "squash"], default="crop",
                   help="crop = resize short side + center crop (keeps aspect). "
                        "squash = stretch to a square (old behaviour).")
    p.add_argument("--edge_source", choices=["compute", "file"], default="compute",
                   help="compute = run Canny on the processed image (always aligned). "
                        "file = load precomputed <edges_dir>/<file_name>.pt")
    p.add_argument("--edges_dir", default="edges")
    p.add_argument("--condition", choices=["canny", "depth"], default="canny",
                   help="ControlNet condition type: canny (default) or depth")
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--rebuild_cache", action="store_true")
    p.add_argument("--caption_dropout", type=float, default=0.1)
    # model
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--use_dora", action="store_true")
    p.add_argument("--full_finetune", action="store_true",
                   help="train the whole UNet (no LoRA/DoRA). Saves best/unet/*, "
                        "disables EMA. Needs a large GPU.")
    p.add_argument("--controlnet_scale", type=float, default=1.0)
    # optimisation
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=None,
                   help="default: cfg['grad_accum_steps'] or 4")
    p.add_argument("--max_train_steps_cli", type=int, default=None,
                   help="override training.max_train_steps (optimizer updates)")
    p.add_argument("--epochs_cli", type=int, default=None,
                   help="override training.epochs")
    p.add_argument("--lr_scheduler", default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--snr_gamma", type=float, default=5.0, help="min-SNR gamma, 0 disables")
    p.add_argument("--noise_offset", type=float, default=0.05)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--save_ema", action="store_true")
    # checkpoints / eval / logging
    p.add_argument("--resume_from", default=None, help="checkpoint dir or 'latest'")
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--keep_last", type=int, default=3)
    p.add_argument("--validation_steps", type=int, default=500, help="0 disables sample images")
    p.add_argument("--num_val_images", type=int, default=3)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--log_with", choices=["none", "tensorboard", "wandb"], default="none")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Image / edge preprocessing
# --------------------------------------------------------------------------- #
def fit_image(img, res, mode, resample):
    """Resize (+ center crop) a PIL image to res x res. Returns (img, top, left)."""
    w, h = img.size
    if mode == "squash":
        return img.resize((res, res), resample), 0, 0
    s = res / min(w, h)
    nw, nh = max(res, round(w * s)), max(res, round(h * s))
    img = img.resize((nw, nh), resample)
    left, top = (nw - res) // 2, (nh - res) // 2
    return img.crop((left, top, left + res, top + res)), top, left


_depth_pipe = None
DEPTH_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".depth_model")


def make_depth(img_proc, opts):
    """Return a uint8 [1, res, res] depth map aligned with `img_proc` (already
    fitted to a res x res square). Uses a local Depth Anything V2 Small model
    (.depth_model/); predicted_depth is min-max normalized to 0-255."""
    global _depth_pipe
    if _depth_pipe is None:
        from transformers import pipeline
        _depth_pipe = pipeline("depth-estimation", model=DEPTH_MODEL_DIR,
                               local_files_only=True)
    out = _depth_pipe(img_proc)
    pred = out["predicted_depth"].float().squeeze()
    mn, mx = pred.min(), pred.max()
    pred = (pred - mn) / (mx - mn + 1e-6) * 255.0
    arr = np.asarray(pred.byte().numpy())
    pil = Image.fromarray(arr).resize((opts.resolution, opts.resolution), Image.BILINEAR)
    return torch.from_numpy(np.array(pil)).unsqueeze(0)


def make_edge(img_proc, opts, file_name, orig_size):
    """Return a uint8 [1, res, res] condition map aligned with `img_proc`:
    Canny edges (condition=canny) or a depth map (condition=depth)."""
    if opts.condition == "depth":
        return make_depth(img_proc, opts)
    if opts.edge_source == "compute":
        gray = cv2.cvtColor(np.array(img_proc), cv2.COLOR_RGB2GRAY)
        return torch.from_numpy(cv2.Canny(gray, 100, 200)).unsqueeze(0)

    path = os.path.join(opts.edges_dir, f"{file_name}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Edge file not found: {path}")
    e = torch.load(path, map_location="cpu").float()
    e = e.reshape(-1, *e.shape[-2:])[0]  # first channel of [H,W] / [1,H,W] / [3,H,W]
    if float(e.max()) <= 1.0:
        e = e * 255.0
    eh, ew = e.shape
    ow, oh = orig_size
    if opts.resize_mode == "crop" and abs(ew / eh - ow / oh) > 0.02:
        raise ValueError(
            f"Edge map {ew}x{eh} has a different aspect ratio than image {ow}x{oh} "
            f"({file_name}). Use --resize_mode squash or --edge_source compute."
        )
    pil = Image.fromarray(e.clamp(0, 255).byte().numpy())
    pil, _, _ = fit_image(pil, opts.resolution, opts.resize_mode, Image.BILINEAR)
    return torch.from_numpy(np.array(pil)).unsqueeze(0)


@torch.no_grad()
def encode_prompts(prompts, tokenizers, encoders, device):
    """SDXL text conditioning: penultimate hidden states of both encoders (concat)
    + pooled projection of the second encoder."""
    embeds, pooled = [], None
    for tok, enc in zip(tokenizers, encoders):
        ids = tok(
            prompts,
            padding="max_length",
            max_length=tok.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        out = enc(ids, output_hidden_states=True)
        embeds.append(out.hidden_states[-2])
        # Only the last encoder (CLIP-G, CLIPTextModelWithProjection) carries a
        # projection; the first (CLIPTextModel) returns BaseModelOutputWithPooling,
        # which has no `text_embeds` attribute (transformers >= 4.45 / 5.x).
        if hasattr(out, "text_embeds"):
            pooled = out.text_embeds
    if pooled is None:
        raise RuntimeError("No encoder output provided `text_embeds` (pooled CLIP-G embedding).")
    return torch.cat(embeds, dim=-1), pooled


# --------------------------------------------------------------------------- #
# Cache (latents + text embeddings + edges)
# --------------------------------------------------------------------------- #
def build_cache(opts, items, image_dir, cache_path, device):
    res = opts.resolution
    fp = hashlib.md5(
        json.dumps([[i["file_name"], i["caption"]] for i in items]
                   + [res, opts.resize_mode, opts.edge_source, opts.condition]).encode()
    ).hexdigest()

    if os.path.exists(cache_path) and not opts.rebuild_cache:
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        if blob.get("fingerprint") == fp:
            print(f"Loaded cache: {cache_path} ({len(blob['samples'])} samples)")
            return blob["samples"], blob["empty"]
        print("Cache fingerprint mismatch - rebuilding.")

    print("Building latent / text-embedding cache (one-off)...")
    tokenizers = [
        CLIPTokenizer.from_pretrained(SDXL, subfolder="tokenizer"),
        CLIPTokenizer.from_pretrained(SDXL, subfolder="tokenizer_2"),
    ]
    encoders = [
        CLIPTextModel.from_pretrained(SDXL, subfolder="text_encoder").to(device).eval(),
        CLIPTextModelWithProjection.from_pretrained(SDXL, subfolder="text_encoder_2").to(device).eval(),
    ]
    vae = AutoencoderKL.from_pretrained(SDXL, subfolder="vae").to(device).eval()  # fp32
    sf = vae.config.scaling_factor  # 0.13025 for SDXL (NOT 0.18215)

    samples, skipped = [], 0
    for item in tqdm(items, desc="Caching"):
        try:
            img = Image.open(os.path.join(image_dir, item["file_name"])).convert("RGB")
            ow, oh = img.size
            img_p, top, left = fit_image(img, res, opts.resize_mode, Image.LANCZOS)
            edge = make_edge(img_p, opts, item["file_name"], (ow, oh))

            x = torch.from_numpy(np.array(img_p)).permute(2, 0, 1).float() / 127.5 - 1.0
            with torch.no_grad():
                dist = vae.encode(x.unsqueeze(0).to(device)).latent_dist
                mean, std = dist.mean * sf, dist.std * sf

            pe, pooled = encode_prompts([item["caption"]], tokenizers, encoders, device)
            samples.append({
                "mean": mean.squeeze(0).float().cpu(),
                "std": std.squeeze(0).float().cpu(),
                "prompt_embeds": pe.squeeze(0).to(torch.bfloat16).cpu(),
                "pooled": pooled.squeeze(0).to(torch.bfloat16).cpu(),
                # SDXL micro-conditioning: original size, crop top-left, target size
                "time_ids": torch.tensor([oh, ow, top, left, res, res], dtype=torch.float32),
                "edge": edge.contiguous(),
            })
        except Exception as e:  # keep going on a bad sample
            skipped += 1
            print(f"[skip] {item.get('file_name')}: {e}")
    if not samples:
        raise RuntimeError("No usable samples after preprocessing.")

    pe, pooled = encode_prompts([""], tokenizers, encoders, device)
    empty = {
        "prompt_embeds": pe.squeeze(0).to(torch.bfloat16).cpu(),
        "pooled": pooled.squeeze(0).to(torch.bfloat16).cpu(),
    }
    print(f"Cached {len(samples)} samples ({skipped} skipped).")
    torch.save({"fingerprint": fp, "samples": samples, "empty": empty}, cache_path)

    del vae, encoders, tokenizers
    gc.collect()
    torch.cuda.empty_cache()
    return samples, empty


class CachedDataset(Dataset):
    def __init__(self, samples, empty, train, caption_dropout=0.0):
        self.samples, self.empty = samples, empty
        self.train, self.caption_dropout = train, caption_dropout

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        cond = self.empty if (self.train and random.random() < self.caption_dropout) else s
        return {
            "mean": s["mean"],
            "std": s["std"],
            "prompt_embeds": cond["prompt_embeds"],
            "pooled": cond["pooled"],
            "time_ids": s["time_ids"],
            "edge": s["edge"],
        }


# --------------------------------------------------------------------------- #
# Model helpers
# --------------------------------------------------------------------------- #
def compute_snr(noise_scheduler, timesteps):
    ac = noise_scheduler.alphas_cumprod.to(timesteps.device)[timesteps]
    return ac / (1.0 - ac)  # (sqrt(ac)/sqrt(1-ac))**2


def predict_noise(unet, controlnet, noisy, timesteps, batch, weight_dtype, device, cn_scale):
    pe = batch["prompt_embeds"].to(device, weight_dtype)
    pooled = batch["pooled"].to(device, weight_dtype)
    time_ids = batch["time_ids"].to(device)
    edge = (batch["edge"].to(device).float() / 255.0).repeat(1, 3, 1, 1).to(weight_dtype)
    added = {"text_embeds": pooled, "time_ids": time_ids}

    with torch.no_grad():  # ControlNet is frozen
        down, mid = controlnet(
            noisy, timesteps,
            encoder_hidden_states=pe,
            added_cond_kwargs=added,
            controlnet_cond=edge,
            conditioning_scale=cn_scale,
            return_dict=False,
        )
    # NOTE: residuals are direct kwargs of the UNet (NOT part of added_cond_kwargs).
    return unet(
        noisy, timesteps,
        encoder_hidden_states=pe,
        added_cond_kwargs=added,
        down_block_additional_residuals=[d.to(weight_dtype) for d in down],
        mid_block_additional_residual=mid.to(weight_dtype),
        return_dict=False,
    )[0]


def save_lora_dir(path, accelerator, unet, ema, trainable, use_ema=False):
    """Save trained weights:
    * LoRA/DoRA runs: PEFT format + diffusers format (pipe.load_lora_weights).
      On the current peft/diffusers stack, convert_state_dict_to_diffusers()
      leaves the 'base_model.model.' peft prefix on every key. A standard
      pipe.load_lora_weights() then fails ('target modules base_model.model.*
      not found'), so the prefix is stripped here. Verified: after stripping,
      all LoRA keys attach to a fresh UNet.
    * full fine-tune runs: the whole UNet under <path>/unet.
    """
    os.makedirs(path, exist_ok=True)
    unwrapped = accelerator.unwrap_model(unet)
    if use_ema and ema is not None:
        ema.store(trainable)
        ema.copy_to(trainable)
    try:
        if isinstance(unwrapped, PeftModel):
            unwrapped.save_pretrained(path)
            try:
                sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unwrapped))
                sd = {k.replace("base_model.model.", ""): v for k, v in sd.items()}
                StableDiffusionXLPipeline.save_lora_weights(
                    save_directory=path, unet_lora_layers=sd, safe_serialization=True
                )
            except Exception as e:
                print(f"[warn] diffusers-format LoRA export failed: {e}")
        else:
            # full fine-tune: plain UNet2DConditionModel -> <path>/unet/
            unwrapped.save_pretrained(os.path.join(path, "unet"))
    finally:
        if use_ema and ema is not None:
            ema.restore(trainable)


def save_training_state(out_dir, step, epoch, accelerator, unet, optimizer, lr_scheduler,
                        ema, trainable, best_val, wait, keep_last, best_step=0):
    path = os.path.join(out_dir, f"checkpoint-{step}")
    save_lora_dir(path, accelerator, unet, ema, trainable)
    unwrapped = accelerator.unwrap_model(unet)
    state = {
        "lora": {n: p.detach().cpu() for n, p in unwrapped.named_parameters() if p.requires_grad},
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "global_step": step,
        "epoch": epoch,
        "best_val": best_val,
        "best_step": best_step,
        "wait": wait,
        "ema": ema.state_dict() if ema is not None else None,
    }
    tmp = os.path.join(path, "state.pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, os.path.join(path, "state.pt"))  # atomic: never a half-written state.pt

    ckpts = sorted(
        (d for d in os.listdir(out_dir) if re.fullmatch(r"checkpoint-\d+", d)),
        key=lambda d: int(d.split("-")[1]),
    )
    for old in ckpts[:-keep_last] if keep_last > 0 else []:
        shutil.rmtree(os.path.join(out_dir, old), ignore_errors=True)
    print(f"Saved checkpoint: {path}")


def find_latest_checkpoint(out_dir):
    if not os.path.isdir(out_dir):
        return None
    ckpts = [d for d in os.listdir(out_dir) if re.fullmatch(r"checkpoint-\d+", d)
             and os.path.exists(os.path.join(out_dir, d, "state.pt"))]
    if not ckpts:
        return None
    return os.path.join(out_dir, max(ckpts, key=lambda d: int(d.split("-")[1])))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    opts = parse_args()
    set_seed(opts.seed)

    config = load_config()
    cfg, paths = config["training"], config["paths"]
    out_dir = paths["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    accum = opts.grad_accum or cfg.get("grad_accum_steps", 4)
    max_steps = int(opts.max_train_steps_cli) if opts.max_train_steps_cli else int(cfg["max_train_steps"])
    epochs = int(opts.epochs_cli) if opts.epochs_cli else int(cfg["epochs"])
    lr = float(cfg["learning_rate"])
    patience = int(cfg.get("patience", 5))
    if lr < 5e-5:
        print(f"[note] learning_rate={lr:g} is low for LoRA; 1e-4 is a typical starting point.")

    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=accum,
        log_with=None if opts.log_with == "none" else opts.log_with,
        project_dir=os.path.join(out_dir, "logs"),
    )
    device = accelerator.device
    weight_dtype = torch.bfloat16
    if opts.log_with != "none":
        accelerator.init_trackers(
            "sdxl-flyer-lora",
            config={k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                    for k, v in vars(opts).items()},
        )

    # ---- data (cached) ---------------------------------------------------- #
    with open(paths["captions_file"], "r") as f:
        items = json.load(f)
    if isinstance(items, dict) and "samples" in items:
        items = items["samples"]
    cache_path = os.path.join(
        out_dir, f"cache_r{opts.resolution}_{opts.resize_mode}_{opts.edge_source}_{opts.condition}.pt")
    samples, empty = build_cache(opts, items, paths["image_dir"], cache_path, device)

    idx = list(range(len(samples)))
    random.Random(0).shuffle(idx)
    n_val = max(1, int(len(idx) * opts.val_fraction)) if (len(idx) >= 20 and opts.val_fraction > 0) else 0
    val_samples = [samples[i] for i in idx[:n_val]]
    train_samples = [samples[i] for i in idx[n_val:]]
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")

    train_ds = CachedDataset(train_samples, empty, train=True, caption_dropout=opts.caption_dropout)
    train_dl = DataLoader(train_ds, batch_size=opts.batch_size, shuffle=True, num_workers=0,
                          drop_last=len(train_ds) >= opts.batch_size)
    val_dl = None
    if val_samples:
        val_dl = DataLoader(CachedDataset(val_samples, empty, train=False),
                            batch_size=opts.batch_size, shuffle=False, num_workers=0)

    # ---- models ------------------------------------------------------------ #
    unet = UNet2DConditionModel.from_pretrained(SDXL, subfolder="unet", torch_dtype=weight_dtype)
    unet.enable_gradient_checkpointing()  # enable on the base model, before PEFT wrapping

    if opts.full_finetune:
        # train the whole UNet; params stay bf16 (loaded dtype) under bf16
        # autocast so model+grads+8-bit optimizer fit in ~16 GB
        for p in unet.parameters():
            p.requires_grad = True
        if opts.save_ema:
            print("[note] EMA is disabled for full fine-tune.")
    else:
        lora_kwargs = dict(
            r=opts.rank,
            lora_alpha=opts.rank,
            lora_dropout=opts.lora_dropout,
            target_modules=["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
        )
        if opts.use_dora:
            lora_kwargs["use_dora"] = True
        unet = get_peft_model(unet, LoraConfig(**lora_kwargs))
        for p in unet.parameters():  # base stays bf16, LoRA params train in fp32
            if p.requires_grad:
                p.data = p.data.float()
    unet.to(device)
    if opts.full_finetune:
        n_tr = sum(p.numel() for p in unet.parameters() if p.requires_grad)
        print(f"[full_finetune] trainable params: {n_tr / 1e6:.1f}M (entire UNet)")
    else:
        unet.print_trainable_parameters()

    controlnet = ControlNetModel.from_pretrained(CONTROLNET[opts.condition], torch_dtype=weight_dtype)
    controlnet.requires_grad_(False)
    controlnet.eval().to(device)

    noise_scheduler = DDPMScheduler.from_pretrained(SDXL, subfolder="scheduler")
    T = noise_scheduler.config.num_train_timesteps

    vae = None  # only needed to decode validation samples
    if opts.validation_steps and (val_samples or train_samples):
        vae = AutoencoderKL.from_pretrained(SDXL, subfolder="vae").to(device).eval()  # fp32
    sf = 0.13025 if vae is None else vae.config.scaling_factor

    # ---- optimiser / scheduler / EMA ---------------------------------------- #
    params_to_opt = [p for p in unet.parameters() if p.requires_grad]
    optimizer = AdamW8bit(params_to_opt, lr=lr, betas=(0.9, 0.999),
                          weight_decay=cfg.get("weight_decay", 1e-2))
    lr_scheduler = get_scheduler(
        opts.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=opts.lr_warmup_steps, num_training_steps=max_steps,
    )
    unet, optimizer, train_dl, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dl, lr_scheduler)

    trainable = [p for p in accelerator.unwrap_model(unet).parameters() if p.requires_grad]
    ema = None if opts.full_finetune else ExponentialMovingAverage(
        trainable, decay=opts.ema_decay, use_num_updates=True)

    # ---- resume ------------------------------------------------------------- #
    global_step, start_epoch, best_val, wait, best_step = 0, 0, float("inf"), 0, 0
    if opts.resume_from:
        ckpt = find_latest_checkpoint(out_dir) if opts.resume_from == "latest" else opts.resume_from
        state_path = os.path.join(ckpt, "state.pt") if ckpt else None
        if not state_path or not os.path.exists(state_path):
            raise FileNotFoundError(f"No resumable checkpoint found ({opts.resume_from}): {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        named = dict(accelerator.unwrap_model(unet).named_parameters())
        for n, v in state["lora"].items():
            named[n].data.copy_(v.to(named[n].device))
        optimizer.load_state_dict(state["optimizer"])
        lr_scheduler.load_state_dict(state["lr_scheduler"])
        if ema is not None and state.get("ema") is not None:
            ema.load_state_dict(state["ema"])
        global_step, start_epoch = state["global_step"], state["epoch"]
        best_val, wait = state["best_val"], state["wait"]
        best_step = state.get("best_step", 0)
        print(f"Resumed from {ckpt}: step {global_step}, epoch {start_epoch}")

    # ---- evaluation helpers -------------------------------------------------- #
    @torch.no_grad()
    def evaluate():
        """Deterministic val loss: fixed noise, stratified timesteps, no dropout."""
        if val_dl is None:
            return None
        unet.eval()
        g = torch.Generator(device=device).manual_seed(1234)
        bins, losses = 4, []
        for batch in val_dl:
            lat = batch["mean"].to(device)
            for r in range(bins):
                noise = torch.randn(lat.shape, generator=g, device=device, dtype=torch.float32)
                t = torch.full((lat.shape[0],), int((r + 0.5) * T / bins), device=device, dtype=torch.long)
                noisy = noise_scheduler.add_noise(lat, noise, t).to(weight_dtype)
                pred = predict_noise(unet, controlnet, noisy, t, batch, weight_dtype, device,
                                     opts.controlnet_scale)
                losses.append(F.mse_loss(pred.float(), noise).item())
        unet.train()
        return float(np.mean(losses))

    vis_pool = val_samples or train_samples

    @torch.no_grad()
    def sample_images(step):
        """Generate with the real SDXL ControlNet pipeline from held-out edge maps."""
        if vae is None:
            return
        try:
            unwrapped = accelerator.unwrap_model(unet)
            unwrapped.eval()
            pipe = StableDiffusionXLControlNetPipeline(
                vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None,
                unet=unwrapped.get_base_model(),  # UNet with LoRA layers injected in place
                controlnet=controlnet,
                scheduler=EulerDiscreteScheduler.from_pretrained(SDXL, subfolder="scheduler"),
            )
            pipe.set_progress_bar_config(disable=True)
            gen = torch.Generator(device=device).manual_seed(1234)
            neg_pe = empty["prompt_embeds"][None].to(device, weight_dtype)
            neg_pool = empty["pooled"][None].to(device, weight_dtype)
            os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
            for i, s in enumerate(vis_pool[: opts.num_val_images]):
                edge_pil = Image.fromarray(s["edge"][0].numpy()).convert("RGB")
                with torch.autocast("cuda", dtype=weight_dtype):
                    lat = pipe(
                        prompt_embeds=s["prompt_embeds"][None].to(device, weight_dtype),
                        pooled_prompt_embeds=s["pooled"][None].to(device, weight_dtype),
                        negative_prompt_embeds=neg_pe,
                        negative_pooled_prompt_embeds=neg_pool,
                        image=edge_pil,
                        height=opts.resolution, width=opts.resolution,
                        num_inference_steps=25, guidance_scale=5.0,
                        controlnet_conditioning_scale=opts.controlnet_scale,
                        generator=gen, output_type="latent",
                    ).images
                img = vae.decode(lat.float() / sf).sample
                img = ((img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                canvas = Image.new("RGB", (opts.resolution * 2, opts.resolution))
                canvas.paste(edge_pil, (0, 0))
                canvas.paste(Image.fromarray(img), (opts.resolution, 0))
                canvas.save(os.path.join(out_dir, "samples", f"step{step:06d}_{i}.png"))
        except Exception as e:  # never let validation kill the run
            print(f"[warn] sample generation failed: {e}")
        finally:
            accelerator.unwrap_model(unet).train()
            torch.cuda.empty_cache()

    # ---- training ------------------------------------------------------------- #
    print(f"\nSteps: {global_step}/{max_steps} | micro-batch {opts.batch_size} x accum {accum} | "
          f"lr {lr:g} | rank {opts.rank}\n")
    unet.train()
    progress = tqdm(total=max_steps, initial=global_step, disable=not accelerator.is_local_main_process)
    running, last_epoch_loss, bad_streak = [], float("nan"), 0
    stop, interrupted, epoch = False, False, start_epoch
    t_last, ema_sps, peak_mem_gb = time.time(), 0.0, 0.0

    try:
        for epoch in range(start_epoch, epochs):
            epoch_start, epoch_losses = time.time(), []
            for batch in train_dl:
                if global_step >= max_steps:
                    stop = True
                    break
                with accelerator.accumulate(unet):
                    mean, std = batch["mean"].to(device), batch["std"].to(device)
                    latents = mean + std * torch.randn_like(std)  # sample the VAE posterior
                    noise = torch.randn_like(latents)
                    if opts.noise_offset > 0:
                        noise = noise + opts.noise_offset * torch.randn(
                            latents.shape[0], latents.shape[1], 1, 1, device=device)
                    t = torch.randint(0, T, (latents.shape[0],), device=device).long()
                    noisy = noise_scheduler.add_noise(latents, noise, t).to(weight_dtype)

                    pred = predict_noise(unet, controlnet, noisy, t, batch, weight_dtype, device,
                                         opts.controlnet_scale)
                    loss = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=[1, 2, 3])
                    if opts.snr_gamma > 0:  # min-SNR weighting (epsilon prediction)
                        snr = compute_snr(noise_scheduler, t)
                        w = torch.clamp(snr, max=opts.snr_gamma) / snr
                        loss = loss * w
                    loss = loss.mean()

                    if not torch.isfinite(loss):
                        bad_streak += 1
                        optimizer.zero_grad(set_to_none=True)
                        print(f"[warn] non-finite loss at step {global_step} (streak {bad_streak})")
                        if bad_streak >= 20:
                            raise RuntimeError("Loss is non-finite for 20 batches in a row - aborting.")
                        continue
                    bad_streak = 0

                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(trainable, opts.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                running.append(loss.detach())
                epoch_losses.append(loss.detach())

                if accelerator.sync_gradients:
                    if ema is not None:
                        ema.update()
                    global_step += 1
                    progress.update(1)

                    now = time.time()
                    step_secs = now - t_last
                    t_last = now
                    ema_sps = step_secs if ema_sps == 0.0 else 0.9 * ema_sps + 0.1 * step_secs
                    peak_mem_gb = max(peak_mem_gb, torch.cuda.max_memory_allocated() / 1e9)

                    if global_step % opts.log_every == 0:
                        avg = torch.stack(running).mean().item()
                        running.clear()
                        cur_lr = lr_scheduler.get_last_lr()[0]
                        progress.set_postfix(loss=f"{avg:.4f}", lr=f"{cur_lr:.2e}",
                                             s_step=f"{ema_sps:.3f}", epoch=epoch + 1)
                        accelerator.log({"train_loss": avg, "lr": cur_lr,
                                         "seconds_per_step": ema_sps,
                                         "peak_gpu_mem_gb": peak_mem_gb}, step=global_step)

                    if opts.checkpointing_steps and global_step % opts.checkpointing_steps == 0:
                        save_training_state(out_dir, global_step, epoch, accelerator, unet, optimizer,
                                            lr_scheduler, ema, trainable, best_val, wait,
                                            opts.keep_last, best_step=best_step)
                    if opts.validation_steps and global_step % opts.validation_steps == 0:
                        sample_images(global_step)

            # ---- end of epoch ---------------------------------------------- #
            if epoch_losses:
                last_epoch_loss = torch.stack(epoch_losses).mean().item()
            val_loss = evaluate()
            print(f"\nEpoch {epoch + 1}/{epochs} | {(time.time() - epoch_start) / 60:.1f} min | "
                  f"train loss {last_epoch_loss:.4f}" + (f" | val loss {val_loss:.4f}" if val_loss is not None else ""))
            accelerator.log({"epoch_train_loss": last_epoch_loss,
                             **({"val_loss": val_loss} if val_loss is not None else {})}, step=global_step)

            if val_loss is not None:  # early stopping / best model use VAL loss, not noisy train loss
                if val_loss < best_val - 1e-5:
                    best_val, wait, best_step = val_loss, 0, global_step
                    save_lora_dir(os.path.join(out_dir, "best"), accelerator, unet, ema, trainable)
                    if opts.save_ema and ema is not None:
                        save_lora_dir(os.path.join(out_dir, "best_ema"), accelerator, unet, ema,
                                      trainable, use_ema=True)
                else:
                    wait += 1
                    if wait >= patience:
                        print("Early stopping (validation loss stopped improving).")
                        break
            if stop:
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted - saving state before exit...")

    progress.close()

    # ---- final save ------------------------------------------------------------ #
    save_training_state(out_dir, global_step, epoch, accelerator, unet, optimizer, lr_scheduler,
                        ema, trainable, best_val, wait, opts.keep_last, best_step=best_step)
    final = os.path.join(out_dir, "final")
    save_lora_dir(final, accelerator, unet, ema, trainable)
    if opts.save_ema and ema is not None:
        save_lora_dir(os.path.join(out_dir, "final_ema"), accelerator, unet, ema, trainable, use_ema=True)
    if not interrupted:
        sample_images(global_step)

    if ema_sps > 0:
        print(f"[metrics] seconds_per_step {ema_sps:.3f} | peak_gpu_mem_gb {peak_mem_gb:.2f} | best_step {best_step}")
    try:
        final_loss = best_val if np.isfinite(best_val) else last_epoch_loss
        log_training_run("sdxl-flyer-lora", os.path.basename(paths["captions_file"]),
                         {"loss": float(final_loss), "steps": global_step,
                          "seconds_per_step": ema_sps, "peak_gpu_mem_gb": peak_mem_gb,
                          "best_step": best_step})
    except Exception as e:
        print(f"[warn] log_training_run failed: {e}")

    accelerator.end_training()
    print(f"Training {'interrupted' if interrupted else 'complete'}. LoRA saved to {final}")


if __name__ == "__main__":
    main()