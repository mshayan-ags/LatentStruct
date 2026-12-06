# `train_image_gen.py` — Every Line Explained in Detail

**File explained:** `train_image_gen.py` (688 lines) — the SDXL + Canny-ControlNet + LoRA trainer for real-estate flyers.
**Sibling files referenced by this code:** `load_config.py`, `log_to_mongo.py` (both explained in the appendix).
**Related doc:** `AGENTS.md` (§5–§9) documents the config and output layout this script produces.

---

## 0. How to read this document

- Every line of the script (L1 → L688) is covered, in source order, grouped into logical blocks.
- Format: `L12` means line 12; `L25–L33` means lines 25 through 33. Blank lines are noted as separators so the numbering stays traceable.
- `L<code>` inline quotes reproduce the code; the explanation underneath tells you *what it does*, *why it exists*, and (where relevant) the math or library behaviour behind it.

### 0.1 The whole pipeline in one paragraph

The script trains a **LoRA adapter** on the SDXL UNet so the model learns the "real-estate flyer" style, while the base UNet, the Canny-ControlNet (which forces generated images to follow an edge map), the VAE and both CLIP text encoders stay frozen. To save GPU memory, image latents, text embeddings and edge maps are computed **once** and cached to disk; training then only runs the UNet + ControlNet with cached inputs. It supports mixed precision (bf16), gradient accumulation, min-SNR loss weighting, noise offset, caption dropout (for CFG), EMA weights, deterministic validation, image sampling every N steps, checkpointing with resume, early stopping and Mongo/JSONL run logging.

---

## 1. Header, environment setup, imports — L1–L76

### 1.1 Shebang and module docstring — L1–L21

- **L1** `#!/usr/bin/env python` — A *shebang*: on Linux/macOS this lets you execute the file directly (`./train_image_gen.py`) and the kernel launches it with the `python` interpreter found on `PATH`. On Windows it is ignored. It has no effect on the code logic.
- **L2** `"""` — Opens the module docstring (a multi-line string literal that Python treats as the module's documentation).
- **L3** `SDXL + LoRA + Canny-ControlNet trainer for real-estate flyers (single GPU).` — The one-line purpose: train a style adapter for SDXL, conditioned by Canny edge maps, on a single GPU.
- **L4** (blank) — Visual separator inside the docstring.
- **L5** `Rewrite of train_image_gen.py with the audit fixes applied.` — States this file is the fixed/audited version; the AGENTS.md table lists it as `scripts/train_image_gen_fixed.py` — this is the same trainer (layout differs by repo).
- **L6** (blank).
- **L7** `Usage` — Docstring section label.
- **L8** `-----` — Markdown-style underline used inside the docstring.
- **L9** `  python train_image_gen.py --save_ema` — Documents the basic run: train and also write EMA-averaged weights.
- **L10** `  python train_image_gen.py --resume_from latest --save_ema` — Documents resuming from the newest checkpoint while keeping EMA saves.
- **L11** (blank).
- **L12** `Notes` — Docstring section label.
- **L13** `-----`.
- **L14** `* Latents and text embeddings are computed ONCE and cached (no geometric` — Notes that the cache is *exact* because there is no geometric augmentation.
- **L15** `  augmentation, so caching is exact). The VAE encoder and both text encoders are` — Continues the note: VAE + both CLIP encoders are only needed for the one-off cache build.
- **L16** `  then freed from the GPU.` — After caching, those heavy models are deleted so VRAM is freed for training.
- **L17** `* `max_train_steps` / `--checkpointing_steps` count OPTIMIZER updates` — Important: step counters mean *optimizer updates*, not micro-batches.
- **L18** `  (micro-batches x grad accumulation), not micro-batches.` — With batch 1 and accum 4, one "step" = 4 images.
- **L19** `* Old checkpoints from the previous script are NOT compatible (different VAE` — Warns checkpoints from the pre-audit script won't load.
- **L20** `  scaling, text conditioning and LoRA layout). Start fresh.` — Reasons: different `scaling_factor`, text conditioning layout and LoRA weight layout.
- **L21** `"""` — Closes the docstring. (In Python this docstring is still part of the module's compiled bytecode but does nothing at runtime.)

### 1.2 First import + critical env var — L22–L25

- **L22** `import os` — Imports the `os` module (OS interaction: env vars, paths, directories).
- **L23** (blank).
- **L24** `# Must be set before torch is imported.` — Comment explaining *why* the next line is before the torch import.
- **L25** `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")` — Sets PyTorch's CUDA caching-allocator config **before torch is imported** (the allocator reads it at import time). `setdefault` means: only set it if the user hasn't already exported it. `expandable_segments:True` makes the allocator use expandable memory segments (available on CUDA 12.x), which reduces fragmentation and out-of-memory failures in long training runs.

### 1.3 Standard-library imports — L27–L35

- **L27** `import argparse` — Command-line argument parsing (used by `parse_args()`).
- **L28** `import gc` — The garbage collector module; used after caching to free unreferenced GPU tensors/objects.
- **L29** `import hashlib` — Provides MD5 hashing; used to build the cache *fingerprint* so stale caches are detected.
- **L30** `import json` — JSON parsing/serialization; used to read the captions file and serialize the fingerprint.
- **L31** `import random` — Python's PRNG; used for caption dropout and the (deterministically seeded) train/val split.
- **L32** `import re` — Regular expressions; used to find/parse `checkpoint-<digits>` directory names.
- **L33** `import shutil` — High-level file operations; used to `rmtree` (delete) pruned old checkpoints.
- **L34** `import sys` — Interpreter access; used for stdout reconfiguration and `sys.argv` handling by argparse.
- **L35** `import time` — Time measurement; used to time epochs.

### 1.4 Third-party imports — L37–L64

- **L37** `import cv2` — OpenCV; used for Canny edge detection (and colour conversion).
- **L38** `import numpy as np` — NumPy; used for arrays and image ↔ tensor conversions.
- **L39** `import torch` — PyTorch core (tensors, autograd, CUDA).
- **L40** `import torch.nn.functional as F` — PyTorch's functional NN API; provides `F.mse_loss` used for the training/validation losses.
- **L41** `from PIL import Image` — Pillow; used for image loading/resizing/cropping and saving sample images.
- **L42** `from torch.utils.data import DataLoader, Dataset` — PyTorch data pipeline; `Dataset` is subclassed by `CachedDataset`, `DataLoader` iterates minibatches.
- **L43** `from tqdm.auto import tqdm` — Progress bars.
- **L44** (blank).
- **L45** `from accelerate import Accelerator` — Hugging Face **Accelerate**: manages device placement, mixed precision, gradient accumulation and (multi-GPU) sync. This script uses it on a single GPU mostly for bf16 autocast + grad accumulation + distributed-safe logging.
- **L46** `from accelerate.utils import set_seed` — Accelerate's `set_seed` seeds Python's `random`, NumPy and torch (CPU+GPU) in one call — makes runs reproducible.
- **L47** `from bitsandbytes.optim import AdamW8bit` — 8-bit AdamW optimizer (state kept in 8-bit) to cut optimizer VRAM/CPU-memory overhead.
- **L48–L56** `from diffusers import (...)` — Multi-line import of diffusers components:
  - **L49** `AutoencoderKL` — The SDXL VAE (encodes images to latents, decodes latents back to images).
  - **L50** `ControlNetModel` — The frozen Canny ControlNet.
  - **L51** `DDPMScheduler` — The *training* noise scheduler (DDPM ε-prediction formulation: adds noise and computes target ε).
  - **L52** `EulerDiscreteScheduler` — The *sampling* scheduler used only for validation image generation.
  - **L53** `StableDiffusionXLControlNetPipeline` — Full SDXL+ControlNet pipeline, constructed manually for validation samples.
  - **L54** `StableDiffusionXLPipeline` — Used only for the class method `save_lora_weights` (diffusers-format LoRA export).
  - **L55** `UNet2DConditionModel` — The SDXL denoising UNet that receives LoRA.
- **L57** `from diffusers.optimization import get_scheduler` — Creates LR schedules (cosine with warmup etc.).
- **L58** `from diffusers.utils import convert_state_dict_to_diffusers` — Converts PEFT-format LoRA state dict into diffusers' key layout so `pipe.load_lora_weights` works.
- **L59** `from peft import LoraConfig, get_peft_model, get_peft_model_state_dict` — PEFT library: defines the LoRA config, wraps the UNet with LoRA layers, and extracts the LoRA-only state dict.
- **L60** `from torch_ema import ExponentialMovingAverage` — EMA helper over trainable parameters (maintains a slowly-averaged copy of the weights for smoother/better final weights).
- **L61** `from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer` — SDXL's two text encoders: CLIP-L (`text_encoder`, returns penultimate hidden states) and CLIP-G (`text_encoder_2`, an OpenCLIP model with a projection head → `text_embeds`), plus tokenizers.
- **L62** (blank).
- **L63** `from load_config import load_config` — Imports the config loader (YAML/JSON + env overrides; see appendix A).
- **L64** `from log_to_mongo import log_training_run` — Imports the best-effort run logger (MongoDB + local JSONL fallback; see appendix B).

### 1.5 Windows console safety — L66–L70

- **L66** `# Emoji / non-ASCII output crashes some Windows consoles.` — Comment: default Windows console code pages (cp1252 etc.) crash on non-ASCII output.
- **L67** `try:` — Begin guarded attempt.
- **L68** `    sys.stdout.reconfigure(encoding="utf-8", errors="replace")` — Reconfigures stdout to UTF-8 with `replace` error handling so any non-ASCII characters (e.g. `×`, emoji, Greek) print safely instead of raising `UnicodeEncodeError`.
- **L69** `except Exception:` — If the stream can't be reconfigured (e.g. not a regular stream), don't fail.
- **L70** `    pass` — Swallow the error silently.

### 1.6 Model identifiers and TF32 — L72–L76

- **L72** `SDXL = "stabilityai/stable-diffusion-xl-base-1.0"` — Hugging Face repo id of the SDXL 1.0 base model (UNet, VAE, both text encoders, tokenizers and scheduler all live under this repo as subfolders).
- **L73** `CONTROLNET = "diffusers/controlnet-canny-sdxl-1.0"` — Repo id of the SDXL Canny ControlNet.
- **L74** (blank).
- **L75** `torch.backends.cuda.matmul.allow_tf32 = True` — Allows **TF32** for cuBLAS matmuls on Ampere+ GPUs: slightly reduced precision (~10 mantissa bits) but up to ~2× faster; a standard, near-lossless trade-off for training.
- **L76** `torch.backends.cudnn.allow_tf32 = True` — Same for cuDNN convolutions.

---

## 2. Argument parsing — L79–L121

- **L79–L81** `# ---...--- / # Args / # ---...---` — Section banner comments (cosmetic).
- **L82** `def parse_args():` — Defines the CLI parser function.
- **L83** `    p = argparse.ArgumentParser()` — Creates an `ArgumentParser`; `p` is used to register flags.
- **L84** `    # data` — Group comment.

### 2.1 Data flags — L85–L95

- **L85** `p.add_argument("--resolution", type=int, default=512)` — Training resolution in px (square). 512 saves VRAM; 768 gives more detail (per AGENTS.md).
- **L86–L88** `p.add_argument("--resize_mode", choices=["crop", "squash"], default="crop", help=...)` — How to make images square: `crop` = resize the short side to `resolution` then centre-crop (keeps aspect ratio); `squash` = stretch to a square (old behaviour, distorts aspect).
- **L89–L91** `p.add_argument("--edge_source", choices=["compute", "file"], default="compute", help=...)` — Where edge maps come from: `compute` = run Canny on the *processed* image (always pixel-aligned); `file` = load precomputed `<edges_dir>/<file_name>.pt`.
- **L92** `p.add_argument("--edges_dir", default="edges")` — Directory holding precomputed edge `.pt` files (used only with `--edge_source file`).
- **L93** `p.add_argument("--val_fraction", type=float, default=0.05)` — Fraction of samples held out for validation (5%).
- **L94** `p.add_argument("--rebuild_cache", action="store_true")` — Force rebuilding the latent/text/edge cache even if the fingerprint matches.
- **L95** `p.add_argument("--caption_dropout", type=float, default=0.1)` — Probability of replacing a caption with an empty one during training (10%) → teaches the model CFG (classifier-free guidance).

### 2.2 Model flags — L97–L100

- **L97** `p.add_argument("--rank", type=int, default=16)` — LoRA rank `r` (and `lora_alpha`); 32 = stronger capacity shift.
- **L98** `p.add_argument("--lora_dropout", type=float, default=0.0)` — Dropout on LoRA layers; 0.05 helps against overfitting on small datasets.
- **L99** `p.add_argument("--use_dora", action="store_true")` — Switch to **DoRA** (weight-decomposed LoRA) variant.
- **L100** `p.add_argument("--controlnet_scale", type=float, default=1.0)` — `conditioning_scale` for the ControlNet; 0.7–1.0 typical.

### 2.3 Optimisation flags — L102–L111

- **L102** `p.add_argument("--batch_size", type=int, default=1)` — Micro-batch size per optimizer step (1 = minimum VRAM).
- **L103–L104** `p.add_argument("--grad_accum", type=int, default=None, help=...)` — Gradient accumulation steps; `None` falls back to config `grad_accum_steps` or 4.
- **L105** `p.add_argument("--lr_scheduler", default="cosine")` — LR schedule type (passed to `get_scheduler`).
- **L106** `p.add_argument("--lr_warmup_steps", type=int, default=100)` — Linear warmup steps before the cosine decay.
- **L107** `p.add_argument("--max_grad_norm", type=float, default=1.0)` — Gradient clipping norm (prevents exploding gradients).
- **L108** `p.add_argument("--snr_gamma", type=float, default=5.0, help="min-SNR gamma, 0 disables")` — Min-SNR loss-weighting cap; 0 disables it.
- **L109** `p.add_argument("--noise_offset", type=float, default=0.05)` — Amount of extra low-frequency-ish noise offset added to the training noise (improves contrast / helps dark flyers).
- **L110** `p.add_argument("--ema_decay", type=float, default=0.999)` — EMA decay factor.
- **L111** `p.add_argument("--save_ema", action="store_true")` — Also write EMA-averaged LoRA weights (`final_ema/`, `best_ema/`).

### 2.4 Checkpoints / eval / logging flags — L113–L120

- **L113** `p.add_argument("--resume_from", default=None, help="checkpoint dir or 'latest'")` — Resume source: a specific `checkpoint-<N>` dir, or the string `latest`.
- **L114** `p.add_argument("--checkpointing_steps", type=int, default=500)` — Save a checkpoint every N optimizer steps.
- **L115** `p.add_argument("--keep_last", type=int, default=3)` — Keep only the last N checkpoints; prune older ones.
- **L116** `p.add_argument("--validation_steps", type=int, default=500, help="0 disables sample images")` — Generate sample images every N steps; 0 turns it off.
- **L117** `p.add_argument("--num_val_images", type=int, default=3)` — How many held-out samples to generate per validation.
- **L118** `p.add_argument("--log_every", type=int, default=10)` — Log `train_loss`/`lr` every N steps.
- **L119** `p.add_argument("--log_with", choices=["none", "tensorboard", "wandb"], default="none")` — Where metrics go.
- **L120** `p.add_argument("--seed", type=int, default=42)` — RNG seed for full reproducibility.
- **L121** `    return p.parse_args()` — Parses `sys.argv` and returns the namespace (`opts`).

---

## 3. Image / edge preprocessing — L124–L161

### 3.1 `fit_image` — L127–L136

- **L127** `def fit_image(img, res, mode, resample):` — Function: returns a `res×res` image plus the crop offsets. `resample` is a Pillow resampling filter.
- **L128** `    """Resize (+ center crop) a PIL image to res x res. Returns (img, top, left)."""` — Docstring: returns the fitted image and where the crop started (needed for the SDXL micro-conditioning `crop_top/left`).
- **L129** `    w, h = img.size` — Original width/height.
- **L130** `    if mode == "squash":` — If stretching to square:
- **L131** `        return img.resize((res, res), resample), 0, 0` — Directly resize to `res×res`; no crop, offsets 0,0. (Distorts aspect.)
- **L132** `    s = res / min(w, h)` — Scale factor: make the *shorter* side exactly `res`.
- **L133** `    nw, nh = max(res, round(w * s)), max(res, round(h * s))` — New dimensions after scaling, rounded, but **at least `res`** on both sides (rounding could otherwise leave a side slightly under `res`).
- **L134** `    img = img.resize((nw, nh), resample)` — Resize to `(nw, nh)` (short side now == `res`, other side ≥ `res`).
- **L135** `    left, top = (nw - res) // 2, (nh - res) // 2` — Centre-crop offsets: half the excess on each side (integer division).
- **L136** `    return img.crop((left, top, left + res, top + res)), top, left` — Crop the `res×res` centre box; return it plus offsets. Note the return order `(img, top, left)` vs the local `(left, top)` — a deliberate (slightly confusing) swap; callers destructure `img_p, top, left`.

### 3.2 `make_edge` — L139–L161

- **L139** `def make_edge(img_proc, opts, file_name, orig_size):` — Returns a `uint8 [1, res, res]` Canny map aligned with the *processed* image. `orig_size` = the pre-processing size (for aspect validation).
- **L140** `    """Return a uint8 [1, res, res] Canny map aligned with `img_proc`."""` — Docstring.
- **L141** `    if opts.edge_source == "compute":` — Branch A: compute edges here.
- **L142** `        gray = cv2.cvtColor(np.array(img_proc), cv2.COLOR_RGB2GRAY)` — Convert the processed RGB PIL image → NumPy → grayscale (Canny works on single-channel).
- **L143** `        return torch.from_numpy(cv2.Canny(gray, 100, 200)).unsqueeze(0)` — `cv2.Canny` with thresholds (100, 200) finds edges; wrap in a tensor and add a channel dim → shape `[1, res, res]`. Already aligned with `img_proc` because it was computed *after* resize/crop.
- **L144** (blank).
- **L145** `    path = os.path.join(opts.edges_dir, f"{file_name}.pt")` — Branch B (file): build the path to the precomputed edge file.
- **L146** `    if not os.path.exists(path):` — Guard against missing files:
- **L147** `        raise FileNotFoundError(f"Edge file not found: {path}")` — Hard error (a missing edge file is a config mistake, not a skippable sample).
- **L148** `    e = torch.load(path, map_location="cpu").float()` — Load the tensor to CPU and cast to float32.
- **L149** `    e = e.reshape(-1, *e.shape[-2:])[0]  # first channel of [H,W] / [1,H,W] / [3,H,W]` — Flatten leading dims and take channel 0 → supports stored shapes `[H,W]`, `[1,H,W]` or `[3,H,W]` (comment explains).
- **L150** `    if float(e.max()) <= 1.0:` — If the map is stored in 0–1 range:
- **L151** `        e = e * 255.0` — Scale to 0–255 (uint8 convention used everywhere).
- **L152** `    eh, ew = e.shape` — Edge map height/width.
- **L153** `    ow, oh = orig_size` — Original image width/height (note: PIL `size` is (w,h), so `ow`=width, `oh`=height).
- **L154** `    if opts.resize_mode == "crop" and abs(ew / eh - ow / oh) > 0.02:` — In crop mode the aspect ratios must match (else the crop offsets won't align):
- **L155–L158** `        raise ValueError(...)` — Raise a descriptive error telling the user to use `--resize_mode squash` or `--edge_source compute`.
- **L159** `    pil = Image.fromarray(e.clamp(0, 255).byte().numpy())` — Clamp to [0,255], cast to uint8, convert to PIL.
- **L160** `    pil, _, _ = fit_image(pil, opts.resolution, opts.resize_mode, Image.BILINEAR)` — Apply the *same* resize/crop as the image (BILINEAR is fine for edge maps) so they stay aligned.
- **L161** `    return torch.from_numpy(np.array(pil)).unsqueeze(0)` — Back to a `[1, res, res]` uint8 tensor.

---

## 4. Text conditioning: `encode_prompts` — L164–L186

- **L164** `@torch.no_grad()` — Decorator: no autograd graph / gradient tracking during encoding (freeze-time computation).
- **L165** `def encode_prompts(prompts, tokenizers, encoders, device):` — Encodes a list of prompts through both SDXL text encoders.
- **L166** `    """SDXL text conditioning: penultimate hidden states of both encoders (concat)` — Docstring start.
- **L167** `    + pooled projection of the second encoder."""` — Explains the SDXL conditioning format (below).
- **L168** `    embeds, pooled = [], None` — `embeds` collects per-encoder hidden states; `pooled` will hold CLIP-G's pooled projection.
- **L169** `    for tok, enc in zip(tokenizers, encoders):` — Iterate over the (tokenizer, encoder) pairs — CLIP-L pair first, then CLIP-G pair.
- **L170–L175** `ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)` — Tokenize: pad every prompt to the tokenizer's max length (77 for SDXL), truncate longer captions, return PyTorch tensors, move to device. `model_max_length` is 77 for both CLIP tokenizers.
- **L176** `        out = enc(ids, output_hidden_states=True)` — Forward through the encoder with all hidden layers returned.
- **L177** `        embeds.append(out.hidden_states[-2])` — Take the **penultimate** hidden state (`-2` because `[-1]` is the final layer, whose semantics are known to be worse for diffusion conditioning — this is the documented SDXL recipe). Shape `[1, 77, 768]` for CLIP-L, `[1, 77, 1280]` for CLIP-G.
- **L178–L181** `        # Only the last encoder (CLIP-G, ...) carries a projection; ...` — Comment: only `CLIPTextModelWithProjection` exposes `text_embeds`; plain `CLIPTextModel` returns `BaseModelOutputWithPooling` which lacks that attribute in transformers ≥ 4.45 / 5.x — hence the `hasattr` guard.
- **L182** `        if hasattr(out, "text_embeds"):` — If this encoder produced a pooled projection:
- **L183** `            pooled = out.text_embeds` — Capture it (CLIP-G gives shape `[1, 1280]`).
- **L184** `    if pooled is None:` — Safety check:
- **L185** `        raise RuntimeError("No encoder output provided `text_embeds` (pooled CLIP-G embedding).")` — Hard fail if CLIP-G didn't provide the pooled vector (would silently break SDXL conditioning otherwise).
- **L186** `    return torch.cat(embeds, dim=-1), pooled` — Concatenate both encoders' sequences along the feature dim → `[1, 77, 768+1280=2048]`; return it plus the pooled `[1, 1280]` vector. This is exactly SDXL's `prompt_embeds` + `pooled_prompt_embeds` conditioning pair.

---

## 5. Cache build: `build_cache` — L189–L258

- **L189–L191** `# ---...--- / # Cache (latents + text embeddings + edges) / # ---...---` — Section banner.
- **L192** `def build_cache(opts, items, image_dir, cache_path, device):` — One-off pass that precomputes latents, text embeddings and edge maps for every sample. Args: CLI opts, the caption records, image dir, target cache file, compute device.
- **L193** `    res = opts.resolution` — Shorthand for the resolution.
- **L194** `    fp = hashlib.md5(` — Start computing a cache *fingerprint* (MD5).
- **L195–L197** `json.dumps([[i["file_name"], i["caption"]] for i in items] + [res, opts.resize_mode, opts.edge_source]).encode()` — Serialize: every (filename, caption) pair plus resolution, resize mode and edge source. If any of these change, the hash changes.
- **L198** `).hexdigest()` — Finish the MD5 → 32-char hex string.
- **L199** `    if os.path.exists(cache_path) and not opts.rebuild_cache:` — If a cache file exists and we aren't forcing a rebuild:
- **L200** `        blob = torch.load(cache_path, map_location="cpu", weights_only=False)` — Load it (to CPU; `weights_only=False` allows arbitrary Python objects like lists of dicts — needed since this is a custom blob, not a model).
- **L201** `        if blob.get("fingerprint") == fp:` — Does the stored fingerprint match the current inputs?
- **L202** `            print(f"Loaded cache: {cache_path} ({len(blob['samples'])} samples)")` — Inform the user the cache is valid and reused.
- **L203** `            return blob["samples"], blob["empty"]` — Return the cached samples list and the empty-caption embeddings; skip the expensive build entirely.
- **L204** `        print("Cache fingerprint mismatch - rebuilding.")` — Otherwise warn and fall through to rebuild.
- **L205** (blank).
- **L206** `    print("Building latent / text-embedding cache (one-off)...")` — Notice that the heavy pass is starting.
- **L207–L210** `tokenizers = [CLIPTokenizer.from_pretrained(SDXL, subfolder="tokenizer"), CLIPTokenizer.from_pretrained(SDXL, subfolder="tokenizer_2")]` — Load both SDXL tokenizers from the base repo: `tokenizer` (CLIP-L vocab) and `tokenizer_2` (CLIP-G vocab).
- **L211–L214** `encoders = [CLIPTextModel.from_pretrained(SDXL, subfolder="text_encoder").to(device).eval(), CLIPTextModelWithProjection.from_pretrained(SDXL, subfolder="text_encoder_2").to(device).eval()]` — Load both text encoders, move to device, set eval mode (no dropout/BatchNorm stats changes).
- **L215** `    vae = AutoencoderKL.from_pretrained(SDXL, subfolder="vae").to(device).eval()  # fp32` — Load the SDXL VAE (kept in fp32 on purpose — the VAE is numerically sensitive in low precision).
- **L216** `    sf = vae.config.scaling_factor  # 0.13025 for SDXL (NOT 0.18215)` — The latent scaling factor from the VAE config: **0.13025 for SDXL** (the comment warns against the SD1.x value 0.18215, a classic bug that mis-scales latents).
- **L217** (blank).
- **L218** `    samples, skipped = [], 0` — Accumulators for the per-sample cache entries and the skip counter.
- **L219** `    for item in tqdm(items, desc="Caching"):` — Iterate over all caption records with a progress bar.
- **L220** `        try:` — Per-sample error handling (one corrupt image must not kill the whole cache):
- **L221** `            img = Image.open(os.path.join(image_dir, item["file_name"])).convert("RGB")` — Open the image from `image_dir`, force 3 RGB channels.
- **L222** `            ow, oh = img.size` — Original (width, height) before any processing.
- **L223** `            img_p, top, left = fit_image(img, res, opts.resize_mode, Image.LANCZOS)` — Fit to `res×res` (LANCZOS = high-quality downscale), capturing the crop offsets.
- **L224** `            edge = make_edge(img_p, opts, item["file_name"], (ow, oh))` — Compute (or load) the Canny edge map aligned to `img_p`; pass original size for aspect validation.
- **L225** (blank).
- **L226** `            x = torch.from_numpy(np.array(img_p)).permute(2, 0, 1).float() / 127.5 - 1.0` — PIL→NumPy→tensor, permute HWC→CHW, and map pixel values [0,255] → [-1,1] (the standard diffusion input normalisation: `x/127.5 − 1`).
- **L227** `            with torch.no_grad():` — No gradients for the frozen VAE:
- **L228** `                dist = vae.encode(x.unsqueeze(0).to(device)).latent_dist` — Encode as a batch of 1; take the **posterior distribution** (`DiagonalGaussianDistribution`) — not a single sampled latent.
- **L229** `                mean, std = dist.mean * sf, dist.std * sf` — Extract posterior mean and std, each scaled by the VAE scaling factor. Storing *both* lets training re-sample a fresh latent every step (`mean + std*randn`) — a cheap form of augmentation.
- **L230** (blank).
- **L231** `            pe, pooled = encode_prompts([item["caption"]], tokenizers, encoders, device)` — Encode the caption → `[1, 77, 2048]` prompt embeds + `[1, 1280]` pooled embeds.
- **L232–L240** `samples.append({...})` — Store one cache record per sample:
  - **L233** `"mean": mean.squeeze(0).float().cpu()` — Posterior mean `[4, 64, 64]` at 512px (spatial = res/8), float32, moved to CPU RAM.
  - **L234** `"std": std.squeeze(0).float().cpu()` — Posterior std, same layout.
  - **L235** `"prompt_embeds": pe.squeeze(0).to(torch.bfloat16).cpu()` — `[77, 2048]` text conditioning, downcast to bf16 (fine for embeddings) and stored on CPU.
  - **L236** `"pooled": pooled.squeeze(0).to(torch.bfloat16).cpu()` — `[1280]` pooled CLIP-G embedding, bf16, CPU.
  - **L237** `# SDXL micro-conditioning: original size, crop top-left, target size` — Comment describing `time_ids`.
  - **L238** `"time_ids": torch.tensor([oh, ow, top, left, res, res], dtype=torch.float32)` — SDXL's extra conditioning tuple `(original_height, original_width, crop_top, crop_left, target_height, target_width)` — lets the model know the true image geometry and where the crop came from.
  - **L239** `"edge": edge.contiguous()` — The `[1, res, res]` uint8 edge map, made memory-contiguous for fast DataLoader copy.
- **L241** `        except Exception as e:  # keep going on a bad sample` — Catch *any* per-sample failure.
- **L242** `            skipped += 1` — Count it.
- **L243** `            print(f"[skip] {item.get('file_name')}: {e}")` — Log which file and why (AGENTS.md troubleshooting: read these lines when nothing survives).
- **L244** `    if not samples:` — If *everything* was skipped:
- **L245** `        raise RuntimeError("No usable samples after preprocessing.")` — Abort with the documented error.
- **L246** (blank).
- **L247** `    pe, pooled = encode_prompts([""], tokenizers, encoders, device)` — Encode the **empty string** caption — used as the CFG negative conditioning and for caption dropout.
- **L248–L251** `empty = {"prompt_embeds": pe.squeeze(0).to(torch.bfloat16).cpu(), "pooled": pooled.squeeze(0).to(torch.bfloat16).cpu()}` — Store both as CPU bf16 tensors.
- **L252** `    print(f"Cached {len(samples)} samples ({skipped} skipped).")` — Summary line.
- **L253** `    torch.save({"fingerprint": fp, "samples": samples, "empty": empty}, cache_path)` — Persist the whole cache (fingerprint + samples + empty embeds) to disk.
- **L254** (blank).
- **L255** `    del vae, encoders, tokenizers` — Drop references to the heavy models (they're no longer needed for training).
- **L256** `    gc.collect()` — Force a garbage-collection pass so their memory is actually reclaimed.
- **L257** `    torch.cuda.empty_cache()` — Return cached CUDA memory blocks to the driver (frees VRAM for the UNet/ControlNet).
- **L258** `    return samples, empty` — Hand the cached data back to the caller.

---

## 6. `CachedDataset` — L261–L279

- **L261** `class CachedDataset(Dataset):` — A torch `Dataset` over the precomputed cache.
- **L262** `    def __init__(self, samples, empty, train, caption_dropout=0.0):` — Constructor; `train` toggles dropout behaviour, `caption_dropout` is its probability.
- **L263** `        self.samples, self.empty = samples, empty` — Store the cache records and the empty embeddings.
- **L264** `        self.train, self.caption_dropout = train, caption_dropout` — Store the mode and dropout rate.
- **L265** (blank).
- **L266** `    def __len__(self):` — Dataset protocol: number of samples.
- **L267** `        return len(self.samples)` — Just the cache length.
- **L268** (blank).
- **L269** `    def __getitem__(self, i):` — Dataset protocol: fetch sample `i`.
- **L270** `        s = self.samples[i]` — The cache record.
- **L271** `        cond = self.empty if (self.train and random.random() < self.caption_dropout) else s` — **Caption dropout**: during training, with probability `caption_dropout`, replace the conditioning with the empty embeddings (unconditional training) — exactly what makes CFG work at inference. Never applied in validation.
- **L272–L279** `return {...}` — The batch item dict:
  - **L273** `"mean": s["mean"]` — Posterior mean latent.
  - **L274** `"std": s["std"]` — Posterior std (used to sample the latent).
  - **L275** `"prompt_embeds": cond["prompt_embeds"]` — Text conditioning (possibly replaced by empty).
  - **L276** `"pooled": cond["pooled"]` — Pooled conditioning (same replacement logic).
  - **L277** `"time_ids": s["time_ids"]` — Micro-conditioning tuple.
  - **L278** `"edge": s["edge"]` — Canny map.

---

## 7. Model helpers — L282–L314

### 7.1 `compute_snr` — L285–L287

- **L285** `def compute_snr(noise_scheduler, timesteps):` — Compute signal-to-noise ratio for given timesteps (used by min-SNR weighting).
- **L286** `    ac = noise_scheduler.alphas_cumprod.to(timesteps.device)[timesteps]` — `alphas_cumprod` = ᾱₜ = product of `1−βᵢ` up to t; index by the batch timesteps and move to the right device.
- **L287** `    return ac / (1.0 - ac)  # (sqrt(ac)/sqrt(1-ac))**2` — SNR(t) = ᾱₜ/(1−ᾱₜ). The comment shows it equals the squared ratio of the signal gain `√ᾱₜ` to the noise gain `√(1−ᾱₜ)`.

### 7.2 `predict_noise` — L290–L314

- **L290** `def predict_noise(unet, controlnet, noisy, timesteps, batch, weight_dtype, device, cn_scale):` — One forward pass through ControlNet + UNet returning the predicted noise. All parameters are passed explicitly (no globals) so callers control everything.
- **L291** `    pe = batch["prompt_embeds"].to(device, weight_dtype)` — Move/cast text conditioning to the compute dtype (bf16).
- **L292** `    pooled = batch["pooled"].to(device, weight_dtype)` — Same for pooled embeds.
- **L293** `    time_ids = batch["time_ids"].to(device)` — Move micro-conditioning to device (stays fp32 — SDXL expects fp32 time_ids).
- **L294** `    edge = (batch["edge"].to(device).float() / 255.0).repeat(1, 3, 1, 1).to(weight_dtype)` — Edge map: uint8 [0,255] → float [0,1], then repeated from 1 channel to **3 channels** (ControlNet expects an RGB-conditioned input), cast to bf16.
- **L295** `    added = {"text_embeds": pooled, "time_ids": time_ids}` — Assemble the SDXL "added conditioning" kwargs (pooled + micro-conditioning).
- **L296** (blank).
- **L297** `    with torch.no_grad():  # ControlNet is frozen` — The ControlNet is never trained, so no gradients for it:
- **L298–L305** `down, mid = controlnet(noisy, timesteps, encoder_hidden_states=pe, added_cond_kwargs=added, controlnet_cond=edge, conditioning_scale=cn_scale, return_dict=False)` — ControlNet forward: takes the noisy latent, timesteps, text conditioning, edge map as `controlnet_cond`, and `conditioning_scale` (how strongly edges steer the model). `return_dict=False` yields the raw `(down_block_res_samples, mid_block_res_sample)` tuple. These residuals encode "what the edges demand" at each UNet block resolution.
- **L306** `    # NOTE: residuals are direct kwargs of the UNet (NOT part of added_cond_kwargs).` — Important integration comment: SDXL's ControlNet residuals are passed to the UNet as **dedicated kwargs**, not inside `added_cond_kwargs` (a common wiring mistake that silently disables conditioning).
- **L307–L314** `return unet(noisy, timesteps, encoder_hidden_states=pe, added_cond_kwargs=added, down_block_additional_residuals=[d.to(weight_dtype) for d in down], mid_block_additional_residual=mid.to(weight_dtype), return_dict=False)[0]` — UNet forward with the ControlNet residuals injected (each cast to bf16 to match the UNet weights); `return_dict=False[0]` extracts the predicted noise tensor.

---

## 8. `save_lora_dir` — L317–L335

- **L317** `def save_lora_dir(path, accelerator, unet, ema, trainable, use_ema=False):` — Saves the LoRA in **both** PEFT format and diffusers format so `pipe.load_lora_weights(dir)` works directly. `use_ema` optionally swaps in EMA weights for the save.
- **L318** `    """Save LoRA in PEFT format + diffusers format (pipe.load_lora_weights)."""` — Docstring.
- **L319** `    os.makedirs(path, exist_ok=True)` — Create the target dir (idempotent).
- **L320** `    unwrapped = accelerator.unwrap_model(unet)` — Accelerate may wrap models (DDP/FSDP); unwrap to the real `PeftModel`.
- **L321** `    if use_ema:` — If saving the EMA copy:
- **L322** `        ema.store(trainable)` — Save the current (non-EMA) params aside.
- **L323** `        ema.copy_to(trainable)` — Copy the EMA-averaged values into the model params (in-place).
- **L324** `    try:` — Begin the save block (with a guaranteed restore):
- **L325** `        unwrapped.save_pretrained(path)` — PEFT's `save_pretrained` writes `adapter_model.bin` + `adapter_config.json` (the raw LoRA weights).
- **L326** `        try:` — Inner guard for the diffusers export (best-effort):
- **L327** `            sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unwrapped))` — Extract only the LoRA state dict from the PEFT model, then remap keys into diffusers' LoRA naming convention (e.g. `lora_A.weight` → `to_q.lora_A.weight` with the diffusers prefix layout).
- **L328–L330** `            StableDiffusionXLPipeline.save_lora_weights(save_directory=path, unet_lora_layers=sd, safe_serialization=True)` — Write `pytorch_lora_weights.safetensors` (diffusers format, safetensors = safe + fast), so a standard SDXL pipeline can load it without conversion.
- **L331** `        except Exception as e:` — If the diffusers export fails:
- **L332** `            print(f"[warn] diffusers-format LoRA export failed: {e}")` — Warn but don't fail the run (PEFT copy is still saved).
- **L333** `    finally:` — Always restore:
- **L334** `        if use_ema:` — Only if we swapped:
- **L335** `            ema.restore(trainable)` — Put the real (non-EMA) weights back so training continues from the live params.

---

## 9. `save_training_state` — L338–L363

- **L338** `def save_training_state(out_dir, step, epoch, accelerator, unet, optimizer, lr_scheduler, ema, trainable, best_val, wait, keep_last):` — Saves a full resumable checkpoint: LoRA weights + optimizer/scheduler/EMA state + progress counters.
- **L339** `    path = os.path.join(out_dir, f"checkpoint-{step}")` — Checkpoint dir named by the global step.
- **L340** `    save_lora_dir(path, accelerator, unet, ema, trainable)` — First write the LoRA weights (both formats) into that dir.
- **L341** `    unwrapped = accelerator.unwrap_model(unet)` — Unwrap for direct parameter access.
- **L342** `    state = {` — Start the state dict:
- **L343** `        "lora": {n: p.detach().cpu() for n, p in unwrapped.named_parameters() if p.requires_grad},` — Snapshot every trainable (LoRA) parameter, detached and moved to CPU (safe for `torch.load(..., weights_only=False)` + direct copy on resume).
- **L344** `        "optimizer": optimizer.state_dict(),` — Full optimizer state (momentum/step counts — required for seamless LR/Adam continuation).
- **L345** `        "lr_scheduler": lr_scheduler.state_dict(),` — Scheduler state (warmup/cosine position).
- **L346** `        "ema": ema.state_dict(),` — EMA shadow weights.
- **L347** `        "global_step": step,` — Optimizer-update counter.
- **L348** `        "epoch": epoch,` — Current epoch index.
- **L349** `        "best_val": best_val,` — Best validation loss so far (for early stopping continuity).
- **L350** `        "wait": wait,` — Patience counter.
- **L351** `    }` — Close the dict.
- **L352** `    tmp = os.path.join(path, "state.pt.tmp")` — Temporary path for atomic write.
- **L353** `    torch.save(state, tmp)` — Write to the temp file first.
- **L354** (blank).
- **L355** `    os.replace(tmp, os.path.join(path, "state.pt"))  # atomic: never a half-written state.pt` — Atomically rename tmp → final. If the process dies mid-write, only the `.tmp` is corrupt and `state.pt` (if present) stays valid — so resume never sees a half-written checkpoint.
- **L356** (blank).
- **L357** `    ckpts = sorted(` — Start collecting existing checkpoints for pruning:
- **L358** `        (d for d in os.listdir(out_dir) if re.fullmatch(r"checkpoint-\d+", d)),` — All dirs whose names are exactly `checkpoint-` + digits (avoids touching `final/`, `best/`, `samples/`…).
- **L359** `        key=lambda d: int(d.split("-")[1]),` — Sort numerically by step (not lexicographically — `checkpoint-1000` must come after `checkpoint-500`).
- **L360** `    )` — Close `sorted`.
- **L361** `    for old in ckpts[:-keep_last] if keep_last > 0 else []:` — Everything except the last `keep_last` (or nothing if `keep_last ≤ 0`):
- **L362** `        shutil.rmtree(os.path.join(out_dir, old), ignore_errors=True)` — Recursively delete the pruned checkpoint; `ignore_errors=True` tolerates races/perms.
- **L363** `    print(f"Saved checkpoint: {path}")` — Confirmation.

---

## 10. `find_latest_checkpoint` — L366–L373

- **L366** `def find_latest_checkpoint(out_dir):` — Locates the newest *valid* checkpoint for `--resume_from latest`.
- **L367** `    if not os.path.isdir(out_dir):` — No output dir at all:
- **L368** `        return None` — Nothing to resume from.
- **L369–L370** `ckpts = [d for d in os.listdir(out_dir) if re.fullmatch(r"checkpoint-\d+", d) and os.path.exists(os.path.join(out_dir, d, "state.pt"))]` — Checkpoint dirs that also contain a `state.pt` (a dir with only LoRA weights is not resumable).
- **L371** `    if not ckpts:` — None found:
- **L372** `        return None` — Signal "no checkpoint".
- **L373** `    return os.path.join(out_dir, max(ckpts, key=lambda d: int(d.split("-")[1])))` — Return the path of the numerically-largest step.

---

## 11. `main()` — part 1: configuration & setup — L379–L409

- **L376–L378** `# ---...--- / # Main / # ---...---` — Section banner.
- **L379** `def main():` — The entry point (invoked by the `if __name__ == "__main__"` guard at the bottom).
- **L380** `    opts = parse_args()` — Parse CLI flags into `opts`.
- **L381** `    set_seed(opts.seed)` — Seed Python `random`, NumPy, torch CPU+GPU (and `torch.backends.cudnn` determinism flags) so the run is reproducible.
- **L382** (blank).
- **L383** `    config = load_config()` — Load the merged config (defaults ← file ← env overrides; see appendix A). `config` has `training` and `paths` sections.
- **L384** `    cfg, paths = config["training"], config["paths"]` — Unpack the two sections into local names.
- **L385** `    out_dir = paths["output_dir"]` — Where checkpoints/samples/logs go (e.g. `output`).
- **L386** `    os.makedirs(out_dir, exist_ok=True)` — Create it (idempotent).
- **L387** (blank).
- **L388** `    accum = opts.grad_accum or cfg.get("grad_accum_steps", 4)` — Gradient accumulation steps: CLI flag wins, else config, else 4.
- **L389** `    max_steps = int(cfg["max_train_steps"])` — Total optimizer-update budget (default 10000).
- **L390** `    epochs = int(cfg["epochs"])` — Epoch count (default 50).
- **L391** `    lr = float(cfg["learning_rate"])` — Learning rate (default 1e-4).
- **L392** `    patience = int(cfg.get("patience", 5))` — Early-stopping patience in epochs.
- **L393** `    if lr < 5e-5:` — Heuristic guard:
- **L394** `        print(f"[note] learning_rate={lr:g} is low for LoRA; 1e-4 is a typical starting point.")` — Warn that very low LR converges slowly for LoRA (per AGENTS.md §6.4).
- **L395** (blank).
- **L396–L401** `accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=accum, log_with=None if opts.log_with == "none" else opts.log_with, project_dir=os.path.join(out_dir, "logs"))` — Build the Accelerator:
  - `mixed_precision="bf16"` — bf16 autocast for forward/backward (bf16 has the same exponent range as fp32, so it's far more stable than fp16 for training).
  - `gradient_accumulation_steps=accum` — Lets accelerate's `accumulate()` context handle accumulation math.
  - `log_with` — `None`/`"tensorboard"`/`"wandb"`.
  - `project_dir` — Where tracker logs are written (under `output/logs`).
- **L402** `    device = accelerator.device` — The compute device (`cuda:0` here).
- **L403** `    weight_dtype = torch.bfloat16` — The dtype used for the frozen base model and activations (LoRA params themselves stay fp32).
- **L404** `    if opts.log_with != "none":` — Only when a tracker is requested:
- **L405–L409** `accelerator.init_trackers("sdxl-flyer-lora", config={k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in vars(opts).items()})` — Initialise the tracker named `sdxl-flyer-lora`, logging every CLI option as a config value (non-scalar values stringified so the tracker accepts them).

## 12. `main()` — part 2: data loading & cache — L411–L433

- **L411** `    # ---- data (cached) ---------------------------------------------------- #` — Section comment.
- **L412** `    with open(paths["captions_file"], "r") as f:` — Open the captions JSON.
- **L413** `        items = json.load(f)` — Parse it.
- **L414** `    if isinstance(items, dict) and "samples" in items:` — Support the older wrapper shape `{"samples": [...]}`:
- **L415** `        items = items["samples"]` — Unwrap to the list.
- **L416–L417** `cache_path = os.path.join(out_dir, f"cache_r{opts.resolution}_{opts.resize_mode}_{opts.edge_source}.pt")` — Cache filename encodes the geometry settings (e.g. `cache_r512_crop_compute.pt`) so incompatible caches never collide.
- **L418** `    samples, empty = build_cache(opts, items, paths["image_dir"], cache_path, device)` — Build or load the cache; get the sample records and the empty-caption embeddings.
- **L419** (blank).
- **L420** `    idx = list(range(len(samples)))` — Index list 0..N-1.
- **L421** `    random.Random(0).shuffle(idx)` — Shuffle with a **fixed seed (0)**, not the global RNG — the train/val split is identical across runs (reproducible; and note: per-image random split, which AGENTS.md §12 flags as a limitation — frames of one video may land in both splits).
- **L422** `    n_val = max(1, int(len(idx) * opts.val_fraction)) if (len(idx) >= 20 and opts.val_fraction > 0) else 0` — Validation count = 5% (min 1) — but **only if** there are ≥ 20 samples and `val_fraction > 0`; otherwise no validation (val loss = None, early stopping disabled).
- **L423** `    val_samples = [samples[i] for i in idx[:n_val]]` — First `n_val` shuffled indices → validation set.
- **L424** `    train_samples = [samples[i] for i in idx[n_val:]]` — The rest → training set.
- **L425** `    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")` — Informational split report.
- **L426** (blank).
- **L427** `    train_ds = CachedDataset(train_samples, empty, train=True, caption_dropout=opts.caption_dropout)` — Training dataset with caption dropout enabled.
- **L428–L429** `train_dl = DataLoader(train_ds, batch_size=opts.batch_size, shuffle=True, num_workers=0, drop_last=len(train_ds) >= opts.batch_size)` — Training loader: shuffle on; **`num_workers=0`** — the samples are precomputed CPU tensors, so no multiprocessing overhead (and it avoids pickling the dataset); `drop_last` only when there are enough samples (avoids dropping a 1-sample dataset to empty).
- **L430** `    val_dl = None` — Default: no validation loader.
- **L431** `    if val_samples:` — If we have a validation set:
- **L432–L433** `val_dl = DataLoader(CachedDataset(val_samples, empty, train=False), batch_size=opts.batch_size, shuffle=False, num_workers=0)` — Validation loader: **no caption dropout** (`train=False`), no shuffle, deterministic order.

## 13. `main()` — part 3: model setup — L435–L464

- **L435** `    # ---- models ------------------------------------------------------------ #` — Section comment.
- **L436** `    unet = UNet2DConditionModel.from_pretrained(SDXL, subfolder="unet", torch_dtype=weight_dtype)` — Load the SDXL UNet in bf16 (frozen base weights stay bf16).
- **L437** `    unet.enable_gradient_checkpointing()  # enable on the base model, before PEFT wrapping` — Trade compute for memory: recompute activations in backward instead of storing them. Must be enabled **before** PEFT wraps the model (comment explains the ordering requirement) — this is what makes 768px training fit.
- **L438** (blank).
- **L439–L444** `lora_kwargs = dict(r=opts.rank, lora_alpha=opts.rank, lora_dropout=opts.lora_dropout, target_modules=["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"])` — LoRA configuration:
  - `r = rank` (16) and `lora_alpha = rank` — PEFT defaults `alpha/r` scaling to `alpha/r`; equal values ⇒ scale 1.
  - `lora_dropout`.
  - `target_modules` — Which module names get LoRA adapters injected: attention `to_q / to_k / to_v / to_out.0` (Q, K, V, out projections) and feed-forward `ff.net.0.proj / ff.net.2` (the two linear layers of the FFN). This matches AGENTS.md's spec.
- **L445** `    if opts.use_dora:` — DoRA requested:
- **L446** `        lora_kwargs["use_dora"] = True` — Enable the DoRA variant (magnitude/方向 decomposition).
- **L447** `    unet = get_peft_model(unet, LoraConfig(**lora_kwargs))` — Wrap the UNet: freezes all original params and injects trainable LoRA matrices at the target modules. Now `unet` is a `PeftModel`.
- **L448** `    for p in unet.parameters():  # base stays bf16, LoRA params train in fp32` — Iterate all params:
- **L449** `        if p.requires_grad:` — Only the LoRA params:
- **L450** `            p.data = p.data.float()` — Cast them to fp32. Training LoRA in fp32 with bf16 autocast is more accurate than training in bf16 (comment: base stays bf16).
- **L451** `    unet.to(device)` — Move the whole model to the accelerator device.
- **L452** `    unet.print_trainable_parameters()` — PEFT convenience: prints e.g. "trainable params: 80.8M / all params: 2.6B". A sanity check that LoRA is actually trainable.
- **L453** (blank).
- **L454** `    controlnet = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=weight_dtype)` — Load the Canny ControlNet in bf16.
- **L455** `    controlnet.requires_grad_(False)` — Freeze every parameter (no autograd through it).
- **L456** `    controlnet.eval().to(device)` — Eval mode + move to device.
- **L457** (blank).
- **L458** `    noise_scheduler = DDPMScheduler.from_pretrained(SDXL, subfolder="scheduler")` — Load the DDPM training scheduler (ε-prediction; `add_noise` + `step` semantics used during training).
- **L459** `    T = noise_scheduler.config.num_train_timesteps` — Number of training timesteps (1000 for SDXL).
- **L460** (blank).
- **L461** `    vae = None  # only needed to decode validation samples` — Default: no VAE.
- **L462** `    if opts.validation_steps and (val_samples or train_samples):` — Only load the VAE if we'll generate samples:
- **L463** `        vae = AutoencoderKL.from_pretrained(SDXL, subfolder="vae").to(device).eval()  # fp32` — Load the VAE in fp32 (decoding is precision-sensitive).
- **L464** `    sf = 0.13025 if vae is None else vae.config.scaling_factor` — Hard-coded SDXL scaling factor fallback when the VAE isn't loaded; otherwise read it from the config (same value).

## 14. `main()` — part 4: optimizer, LR scheduler, EMA — L466–L478

- **L466** `    # ---- optimiser / scheduler / EMA ---------------------------------------- #` — Section comment.
- **L467** `    params_to_opt = [p for p in unet.parameters() if p.requires_grad]` — Collect only trainable (LoRA) parameters — frozen base weights are excluded.
- **L468–L469** `optimizer = AdamW8bit(params_to_opt, lr=lr, betas=(0.9, 0.999), weight_decay=cfg.get("weight_decay", 1e-2))` — **8-bit** AdamW (bitsandbytes) over just the LoRA params; standard Adam betas; weight decay from config (default 1e-2).
- **L470–L473** `lr_scheduler = get_scheduler(opts.lr_scheduler, optimizer=optimizer, num_warmup_steps=opts.lr_warmup_steps, num_training_steps=max_steps)` — Build the schedule (default `cosine`): linear warmup for `lr_warmup_steps` then cosine decay to ~0 over `max_steps` total updates.
- **L474–L475** `unet, optimizer, train_dl, lr_scheduler = accelerator.prepare(unet, optimizer, train_dl, lr_scheduler)` — Accelerate `prepare`: wraps the model/optimizer/loader/scheduler for the configured backend (here: device placement + bf16 autocast + gradient-accumulation-aware step handling; on multi-GPU it would also DDP-wrap).
- **L476** (blank).
- **L477** `    trainable = [p for p in accelerator.unwrap_model(unet).parameters() if p.requires_grad]` — Re-collect trainable params **after** unwrapping (a DDP wrapper changes the parameter objects).
- **L478** `    ema = ExponentialMovingAverage(trainable, decay=opts.ema_decay, use_num_updates=True)` — EMA shadow over the LoRA params; `use_num_updates=True` bias-corrects the decay factor early on (like Adam's bias correction) so the EMA starts tracking properly.

## 15. `main()` — part 5: resume — L480–L496

- **L480** `    # ---- resume ------------------------------------------------------------- #` — Section comment.
- **L481** `    global_step, start_epoch, best_val, wait = 0, 0, float("inf"), 0` — Fresh-run defaults: step 0, epoch 0, best val = +∞, patience wait = 0.
- **L482** `    if opts.resume_from:` — Resume requested:
- **L483** `        ckpt = find_latest_checkpoint(out_dir) if opts.resume_from == "latest" else opts.resume_from` — `latest` → scan for the newest valid checkpoint; otherwise use the given path.
- **L484** `        state_path = os.path.join(ckpt, "state.pt") if ckpt else None` — The state file inside it.
- **L485** `        if not state_path or not os.path.exists(state_path):` — Missing state:
- **L486** `            raise FileNotFoundError(f"No resumable checkpoint found ({opts.resume_from}): {state_path}")` — Hard fail (AGENTS.md §8.2: no silent fresh start).
- **L487** `        state = torch.load(state_path, map_location="cpu", weights_only=False)` — Load the state to CPU.
- **L488** `        named = dict(accelerator.unwrap_model(unet).named_parameters())` — Map param name → current parameter object.
- **L489** `        for n, v in state["lora"].items():` — For each saved LoRA tensor:
- **L490** `            named[n].data.copy_(v.to(named[n].device))` — Copy into the live param's data (keeps autograd graph wiring; a fresh `torch.nn.Parameter` assignment would break PEFT's references).
- **L491** `        optimizer.load_state_dict(state["optimizer"])` — Restore 8-bit Adam state (moments + step counts).
- **L492** `        lr_scheduler.load_state_dict(state["lr_scheduler"])` — Restore schedule position (warmup/cosine phase).
- **L493** `        ema.load_state_dict(state["ema"])` — Restore EMA shadows.
- **L494** `        global_step, start_epoch = state["global_step"], state["epoch"]` — Restore progress counters.
- **L495** `        best_val, wait = state["best_val"], state["wait"]` — Restore early-stopping bookkeeping.
- **L496** `        print(f"Resumed from {ckpt}: step {global_step}, epoch {start_epoch}")` — Confirmation.

## 16. `main()` — part 6: `evaluate()` — L498–L517

- **L498** `    # ---- evaluation helpers -------------------------------------------------- #` — Section comment.
- **L499** `    @torch.no_grad()` — No gradients during evaluation:
- **L500** `    def evaluate():` — Nested closure using `val_dl`, `unet`, `controlnet`, `opts`, `T`, `noise_scheduler`, `device`, `weight_dtype` from the enclosing scope.
- **L501** `        """Deterministic val loss: fixed noise, stratified timesteps, no dropout."""` — Docstring.
- **L502** `        if val_dl is None:` — No validation set:
- **L503** `            return None` — Nothing to compute.
- **L504** `        unet.eval()` — Switch to eval mode.
- **L505** `        g = torch.Generator(device=device).manual_seed(1234)` — A **fixed** CUDA RNG — same noise every evaluation ⇒ val loss is comparable across runs (not a noisy estimate).
- **L506** `        bins, losses = 4, []` — 4 stratified timestep bins; list of per-item losses.
- **L507** `        for batch in val_dl:` — Iterate validation batches:
- **L508** `            lat = batch["mean"].to(device)` — Posterior-mean latents (deterministic — no re-sampling during eval).
- **L509** `            for r in range(bins):` — One pass per timestep bin:
- **L510** `                noise = torch.randn(lat.shape, generator=g, device=device, dtype=torch.float32)` — Fixed-noise sample.
- **L511** `                t = torch.full((lat.shape[0],), int((r + 0.5) * T / bins), device=device, dtype=torch.long)` — One timestep per bin, at the bin **centre** (`(r+0.5)·T/4`) — covers the whole 0..1000 range evenly instead of random sampling.
- **L512** `                noisy = noise_scheduler.add_noise(lat, noise, t).to(weight_dtype)` — `√ᾱₜ·x₀ + √(1−ᾱₜ)·ε` — forward-diffuse the latent with this noise.
- **L513–L514** `                pred = predict_noise(unet, controlnet, noisy, t, batch, weight_dtype, device, opts.controlnet_scale)` — Model's ε prediction (LoRA UNet + frozen ControlNet).
- **L515** `                losses.append(F.mse_loss(pred.float(), noise).item())` — MSE against the true noise; keep as a Python float.
- **L516** `        unet.train()` — Back to train mode.
- **L517** `        return float(np.mean(losses))` — Average across all validation items × bins → the deterministic val loss.

---

## 17. `main()` — part 7: `sample_images()` — L519–L564

- **L519** `    vis_pool = val_samples or train_samples` — Images to visualise: held-out samples if any, otherwise training samples (so sample generation still works with no val split).
- **L520** (blank).
- **L521** `    @torch.no_grad()` — Generation requires no gradients:
- **L522** `    def sample_images(step):` — Generates `num_val_images` images from edge maps using the *real* SDXL+ControlNet pipeline.
- **L523** `        """Generate with the real SDXL ControlNet pipeline from held-out edge maps."""` — Docstring.
- **L524** `        if vae is None:` — VAE not loaded (validation disabled):
- **L525** `            return` — No-op.
- **L526** `        try:` — Whole function wrapped: generation must **never** kill training:
- **L527** `            unwrapped = accelerator.unwrap_model(unet)` — Real `PeftModel`.
- **L528** `            unwrapped.eval()` — Eval mode for sampling.
- **L529–L534** `pipe = StableDiffusionXLControlNetPipeline(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None, unet=unwrapped.get_base_model(),  # UNet with LoRA layers injected in place, controlnet=controlnet, scheduler=EulerDiscreteScheduler.from_pretrained(SDXL, subfolder="scheduler"))` — Manually assemble the pipeline:
  - Text encoders/tokenizers are `None` because we feed **precomputed embeddings** directly (fast, and they're already cached).
  - `unet = unwrapped.get_base_model()` — PEFT's base model **with the LoRA layers injected in place** (no separate LoRA loading needed) — the comment highlights this.
  - `controlnet` — the frozen one.
  - `scheduler` — **Euler** (a fast, high-quality sampler; DDPM is only for training).
- **L535** `            pipe.set_progress_bar_config(disable=True)` — Silence the pipeline's progress bar (we have our own).
- **L536** `            gen = torch.Generator(device=device).manual_seed(1234)` — Fixed seed → the same image every time at a given step (reproducible samples).
- **L537** `            neg_pe = empty["prompt_embeds"][None].to(device, weight_dtype)` — Negative prompt embeds = **empty-string embeddings** (this is what CFG's unconditional branch uses). `[None]` adds the batch dim.
- **L538** `            neg_pool = empty["pooled"][None].to(device, weight_dtype)` — Pooled negative conditioning.
- **L539** `            os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)` — Ensure the samples dir exists.
- **L540** `            for i, s in enumerate(vis_pool[: opts.num_val_images]):` — Generate for the first `num_val_images` (3) held-out samples:
- **L541** `                edge_pil = Image.fromarray(s["edge"][0].numpy()).convert("RGB")` — Edge map `[1,res,res]` → 2D → PIL → RGB (3-channel, as ControlNet expects).
- **L542** `                with torch.autocast("cuda", dtype=weight_dtype):` — bf16 autocast for the denoising loop:
- **L543–L553** `lat = pipe(prompt_embeds=..., pooled_prompt_embeds=..., negative_prompt_embeds=neg_pe, negative_pooled_prompt_embeds=neg_pool, image=edge_pil, height=opts.resolution, width=opts.resolution, num_inference_steps=25, guidance_scale=5.0, controlnet_conditioning_scale=opts.controlnet_scale, generator=gen, output_type="latent").images` — Run 25 denoising steps with CFG scale 5.0 and the given ControlNet scale. `output_type="latent"` returns the denoised latent **without** the VAE decode (and *without* the scaling-factor division — so we must divide by `sf` ourselves).
- **L554** `                img = vae.decode(lat.float() / sf).sample` — Decode: un-scale the latent (`/0.13025`), run the VAE decoder, take `.sample` (the decoded image tensor).
- **L555** `                img = ((img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)` — Normalise [-1,1]→[0,1], clamp, drop batch dim, CHW→HWC, to NumPy, scale to 0–255, uint8.
- **L556** `                canvas = Image.new("RGB", (opts.resolution * 2, opts.resolution))` — Side-by-side canvas: width = 2×res (edge | generated).
- **L557** `                canvas.paste(edge_pil, (0, 0))` — Edge map on the left half.
- **L558** `                canvas.paste(Image.fromarray(img), (opts.resolution, 0))` — Generated image on the right half.
- **L559** `                canvas.save(os.path.join(out_dir, "samples", f"step{step:06d}_{i}.png"))` — Save as e.g. `step000500_0.png` (the AGENTS.md output layout).
- **L560** `        except Exception as e:  # never let validation kill the run` — Any generation error:
- **L561** `            print(f"[warn] sample generation failed: {e}")` — Log and continue training.
- **L562** `        finally:` — Always:
- **L563** `            accelerator.unwrap_model(unet).train()` — Back to train mode.
- **L564** `            torch.cuda.empty_cache()` — Free the VRAM used by the pipeline.

## 18. `main()` — part 8: the training loop — L566–L664

### 18.1 Loop setup — L566–L573

- **L566** `    # ---- training ------------------------------------------------------------- #` — Section comment.
- **L567–L568** `print(f"\nSteps: {global_step}/{max_steps} | micro-batch {opts.batch_size} x accum {accum} | lr {lr:g} | rank {opts.rank}\n")` — Run header: where we start, effective setup.
- **L569** `    unet.train()` — Train mode (activates dropout + grad checkpointing).
- **L570** `    progress = tqdm(total=max_steps, initial=global_step, disable=not accelerator.is_local_main_process)` — Progress bar over *optimizer steps*, starting at the resumed step; disabled on non-main processes (multi-GPU hygiene).
- **L571** `    running, last_epoch_loss, bad_streak = [], float("nan"), 0` — `running` = recent per-step losses for the rolling log; `last_epoch_loss` = last completed epoch's mean; `bad_streak` = consecutive non-finite losses.
- **L572** `    stop, interrupted, epoch = False, False, start_epoch` — Flags: `stop` = hit step budget; `interrupted` = Ctrl-C; `epoch` starts at the resumed epoch.
- **L573** (blank).
- **L574** `    try:` — Outer guard so Ctrl-C can save state:
- **L575** `        for epoch in range(start_epoch, epochs):` — Epoch loop.
- **L576** `            epoch_start, epoch_losses = time.time(), []` — Per-epoch timing and loss list.
- **L577** `            for batch in train_dl:` — Micro-batch loop.
- **L578** `                if global_step >= max_steps:` — Step budget exhausted:
- **L579** `                    stop = True` — Set flag.
- **L580** `                    break` — Exit the batch loop (epoch loop breaks right after).

### 18.2 Per-micro-batch forward/backward — L581–L617

- **L581** `                with accelerator.accumulate(unet):` — Accumulate context: on micro-batches that don't complete a full accumulation cycle, it skips the optimizer step and *retains* gradients; only when `sync_gradients` is True do the step/grad-clip/scheduler updates below actually run. (Single GPU + accum 4: every 4th micro-batch.)
- **L582** `                    mean, std = batch["mean"].to(device), batch["std"].to(device)` — Posterior statistics on device.
- **L583** `                    latents = mean + std * torch.randn_like(std)  # sample the VAE posterior` — Re-sample the latent from the cached posterior each step (different every time — acts as augmentation while remaining exactly consistent with the image).
- **L584** `                    noise = torch.randn_like(latents)` — Standard Gaussian noise target ε.
- **L585** `                    if opts.noise_offset > 0:` — Noise offset enabled:
- **L586–L587** `noise = noise + opts.noise_offset * torch.randn(latents.shape[0], latents.shape[1], 1, 1, device=device)` — Add a per-channel, spatially-constant Gaussian offset (shape `[B,C,1,1]` broadcasts over the 64×64 spatial dims). This biases training toward slightly darker/higher-contrast outputs — the documented trick for dark flyers (AGENTS.md §5).
- **L588** `                    t = torch.randint(0, T, (latents.shape[0],), device=device).long()` — Sample a random timestep per image in `[0, 1000)`.
- **L589** `                    noisy = noise_scheduler.add_noise(latents, noise, t).to(weight_dtype)` — Forward diffusion: `√ᾱₜ·x₀ + √(1−ᾱₜ)·ε`, cast to bf16.
- **L590** (blank).
- **L591–L592** `pred = predict_noise(unet, controlnet, noisy, t, batch, weight_dtype, device, opts.controlnet_scale)` — UNet+ControlNet ε prediction for this batch.
- **L593** `                    loss = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=[1, 2, 3])` — Per-sample MSE (pred vs true ε), averaged over all spatial/channel dims → one scalar per image (needed for per-sample min-SNR weighting).
- **L594** `                    if opts.snr_gamma > 0:  # min-SNR weighting (epsilon prediction)` — Only when enabled:
- **L595** `                        snr = compute_snr(noise_scheduler, t)` — SNR(t) per sample.
- **L596** `                        w = torch.clamp(snr, max=opts.snr_gamma) / snr` — Weight = min(SNR, γ)/SNR — down-weights high-SNR (low-noise) timesteps that otherwise dominate, letting the model learn fine details (Min-SNR paper; γ=5 typical).
- **L597** `                        loss = loss * w` — Apply the weight.
- **L598** `                    loss = loss.mean()` — Average the batch → one scalar.
- **L599** (blank).
- **L600** `                    if not torch.isfinite(loss):` — NaN/Inf guard:
- **L601** `                        bad_streak += 1` — Increment the streak.
- **L602** `                        optimizer.zero_grad(set_to_none=True)` — Clear any partial grads.
- **L603** `                        print(f"[warn] non-finite loss at step {global_step} (streak {bad_streak})")` — Warn.
- **L604** `                        if bad_streak >= 20:` — Sustained failure (AGENTS.md: LR too high or mixed-precision instability):
- **L605** `                            raise RuntimeError("Loss is non-finite for 20 batches in a row - aborting.")` — Abort (caught by nothing → propagates, state already saved on KeyboardInterrupt only; the docs recommend lowering LR / keeping snr_gamma).
- **L606** `                        continue` — Skip this batch entirely.
- **L607** `                    bad_streak = 0` — Reset the streak.
- **L608** (blank).
- **L609** `                    accelerator.backward(loss)` — Backprop (accelerate handles autocast/device sync).
- **L610** `                    if accelerator.sync_gradients:` — Only at accumulation boundaries:
- **L611** `                        accelerator.clip_grad_norm_(trainable, opts.max_grad_norm)` — Clip the **LoRA** gradients' global norm to 1.0.
- **L612** `                    optimizer.step()` — AdamW8bit update (inside `accumulate`, this is a no-op until `sync_gradients`).
- **L613** `                    lr_scheduler.step()` — Advance the LR schedule (also accumulation-aware no-op until sync).
- **L614** `                    optimizer.zero_grad(set_to_none=True)` — Reset gradients (`set_to_none` = cheaper/faster than zeroing buffers).

### 18.3 Bookkeeping on sync (per real step) — L616–L635

- **L616** `                running.append(loss.detach())` — Keep the scalar for the rolling log (detached).
- **L617** `                epoch_losses.append(loss.detach())` — Same for the epoch average.
- **L618** (blank).
- **L619** `                if accelerator.sync_gradients:` — A full optimizer step just completed:
- **L620** `                    ema.update()` — Update the EMA shadows with the current LoRA params.
- **L621** `                    global_step += 1` — Increment the step counter.
- **L622** `                    progress.update(1)` — Advance the bar.
- **L623** (blank).
- **L624** `                    if global_step % opts.log_every == 0:` — Logging interval reached:
- **L625** `                        avg = torch.stack(running).mean().item()` — Mean of the recent losses.
- **L626** `                        running.clear()` — Reset the window.
- **L627** `                        cur_lr = lr_scheduler.get_last_lr()[0]` — Current LR.
- **L628** `                        progress.set_postfix(loss=f"{avg:.4f}", lr=f"{cur_lr:.2e}", epoch=epoch + 1)` — Show on the progress bar.
- **L629** `                        accelerator.log({"train_loss": avg, "lr": cur_lr}, step=global_step)` — Push to the tracker (tensorboard/wandb).
- **L630** (blank).
- **L631** `                    if opts.checkpointing_steps and global_step % opts.checkpointing_steps == 0:` — Checkpoint interval:
- **L632–L633** `                        save_training_state(out_dir, global_step, epoch, accelerator, unet, optimizer, lr_scheduler, ema, trainable, best_val, wait, opts.keep_last)` — Write a resumable checkpoint (+ prune old ones).
- **L634** `                    if opts.validation_steps and global_step % opts.validation_steps == 0:` — Sample interval:
- **L635** `                        sample_images(global_step)` — Generate side-by-side samples.

### 18.4 End of epoch — L637–L659

- **L637** `            # ---- end of epoch ---------------------------------------------- #` — Section comment.
- **L638** `            if epoch_losses:` — If any losses were recorded:
- **L639** `                last_epoch_loss = torch.stack(epoch_losses).mean().item()` — Epoch mean training loss.
- **L640** `            val_loss = evaluate()` — Deterministic validation loss (or None).
- **L641–L642** `print(f"\nEpoch {epoch + 1}/{epochs} | {(time.time() - epoch_start) / 60:.1f} min | train loss {last_epoch_loss:.4f}" + (f" | val loss {val_loss:.4f}" if val_loss is not None else ""))` — Human-readable epoch summary with duration and both losses.
- **L643–L644** `accelerator.log({"epoch_train_loss": last_epoch_loss, **({"val_loss": val_loss} if val_loss is not None else {})}, step=global_step)` — Log epoch metrics (val loss only when it exists).
- **L645** (blank).
- **L646** `            if val_loss is not None:  # early stopping / best model use VAL loss, not noisy train loss` — Only act when validation exists (comment: val loss, not noisy train loss):
- **L647** `                if val_loss < best_val - 1e-5:` — Strict improvement (tolerance avoids tiny jitter):
- **L648** `                    best_val, wait = val_loss, 0` — Update best; reset patience.
- **L649** `                    save_lora_dir(os.path.join(out_dir, "best"), accelerator, unet, ema, trainable)` — Save the current LoRA as `best/`.
- **L650** `                    if opts.save_ema:` — EMA requested:
- **L651–L652** `                        save_lora_dir(os.path.join(out_dir, "best_ema"), accelerator, unet, ema, trainable, use_ema=True)` — Also save `best_ema/` using the EMA-averaged weights.
- **L653** `                else:` — No improvement:
- **L654** `                    wait += 1` — Increment patience.
- **L655** `                    if wait >= patience:` — Patience exhausted:
- **L656** `                        print("Early stopping (validation loss stopped improving).")` — Announce.
- **L657** `                        break` — Exit the epoch loop.
- **L658** `            if stop:` — Step budget reached:
- **L659** `                break` — Exit the epoch loop.
- **L660** `    except KeyboardInterrupt:` — User pressed Ctrl-C:
- **L661** `        interrupted = True` — Mark it.
- **L662** `        print("\nInterrupted - saving state before exit...")` — Announce state save.

## 19. `main()` — part 9: final save & logging — L664–L684

- **L664** `    progress.close()` — Close the progress bar.
- **L665** (blank).
- **L666** `    # ---- final save ------------------------------------------------------------ #` — Section comment.
- **L667–L668** `save_training_state(out_dir, global_step, epoch, accelerator, unet, optimizer, lr_scheduler, ema, trainable, best_val, wait, opts.keep_last)` — Always write a checkpoint at the final step (so Ctrl-C runs are resumable — AGENTS.md §8.3).
- **L669** `    final = os.path.join(out_dir, "final")` — Target dir for the final weights.
- **L670** `    save_lora_dir(final, accelerator, unet, ema, trainable)` — Save `final/` (raw LoRA).
- **L671** `    if opts.save_ema:` — If requested:
- **L672** `        save_lora_dir(os.path.join(out_dir, "final_ema"), accelerator, unet, ema, trainable, use_ema=True)` — Save `final_ema/` (EMA-averaged LoRA).
- **L673** `    if not interrupted:` — Only for clean finishes:
- **L674** `        sample_images(global_step)` — Final sample image set from the finished model.
- **L675** (blank).
- **L676** `    try:` — Best-effort run logging:
- **L677** `        final_loss = best_val if np.isfinite(best_val) else last_epoch_loss` — Report val loss if we have one, else the last epoch's train loss.
- **L678–L679** `log_training_run("sdxl-flyer-lora", os.path.basename(paths["captions_file"]), {"loss": float(final_loss), "steps": global_step})` — Insert the run record (model name, dataset = captions filename, metrics; see appendix B).
- **L680** `    except Exception as e:` — Logging must never break the run:
- **L681** `        print(f"[warn] log_training_run failed: {e}")` — Warn and continue.
- **L682** (blank).
- **L683** `    accelerator.end_training()` — Officially close trackers/backend (flushes tensorboard/wandb).
- **L684** `    print(f"Training {'interrupted' if interrupted else 'complete'}. LoRA saved to {final}")` — Final status line.

## 20. Entry point — L687–L688

- **L687** `if __name__ == "__main__":` — Standard guard: only run `main()` when this file is executed directly (not when imported).
- **L688** `    main()` — Start training.

---

# Appendix A — `load_config.py` (imported by L63, called at L383)

`load_config()` returns `{"training": {...}, "paths": {...}}` with this precedence:

1. Explicit `load_config("path")` argument.
2. `$CONFIG_PATH` env var.
3. `./config.yaml | ./config.yml | ./config.json` in the CWD.
4. The same names next to `load_config.py`, then in its parent.
5. Built-in `DEFAULTS` (below) if nothing is found.

Key mechanics:

- `DEFAULTS` (L25–L41) define the fallback values: `batch_size 1`, `epochs 50`, `learning_rate 1e-4`, `weight_decay 1e-2`, `num_workers 4`, `max_train_steps 10000`, `grad_accum_steps 4`, `patience 5`; paths `./data/captions_new_v2.json`, `./data/images_new`, `output`.
- File values are merged **per section over the defaults** (L116–L120), so a config only needs the keys it changes.
- Env overrides (`TRAIN__LEARNING_RATE=3e-5`, `PATHS__OUTPUT_DIR=runs/x`) are applied in `_apply_env_overrides` (L87–L95): `TRAIN__`/`TRAINING__` → `training` section, `PATHS__` → `paths` section (case-insensitive).
- `_coerce` (L98–L104) force-casts `learning_rate`/`weight_decay` to float and the int keys to int — because YAML 1.1 parses `1e-5` as a *string*; `int(float(x))` also accepts `1e4` notation.
- Missing required paths raise `ValueError` (L128–L130); `config["_source"]` records where the config came from.

# Appendix B — `log_to_mongo.py` (imported by L64, called at L678)

`log_training_run(model_name, dataset_name, metrics, extra=None)`:

- Builds a record with: `model`, `dataset`, `metrics` (made JSON-friendly by `_jsonable`), UTC `created_at`, `host`, `user`, `platform`, `python` version, short git commit (`_git_commit`), and GPU name/count (`_gpu_info`).
- **Always writes a local fallback first** — one JSON line appended to `runs_log.jsonl` (env `RUN_LOG_FALLBACK`) — so a DB outage never loses a run.
- If `MONGO_DISABLE=1|true|yes`, it stops there (local-only).
- Otherwise it connects with `MongoClient(uri, serverSelectionTimeoutMS=3000, ...)` to `MONGO_DB` (default `ml_training`) / `MONGO_COLLECTION` (default `training_runs`) and inserts the record; returns the inserted id or `None` on any failure (never raises out to the trainer).

---

# Appendix C — quick reference

## C.1 CLI flags (all with defaults)

| Flag | Default | Meaning |
|------|---------|---------|
| `--resolution` | 512 | square training/sampling resolution |
| `--resize_mode` | `crop` | `crop` keeps aspect; `squash` stretches |
| `--edge_source` | `compute` | `compute` = Canny on processed image; `file` = load `.pt` |
| `--edges_dir` | `edges` | dir for precomputed edges (file mode) |
| `--val_fraction` | 0.05 | fraction held out for validation |
| `--rebuild_cache` | off | force cache rebuild |
| `--caption_dropout` | 0.1 | P(replace caption with empty) → CFG |
| `--rank` | 16 | LoRA rank |
| `--lora_dropout` | 0.0 | LoRA dropout |
| `--use_dora` | off | DoRA variant |
| `--controlnet_scale` | 1.0 | ControlNet conditioning scale |
| `--batch_size` | 1 | micro-batch |
| `--grad_accum` | cfg | accumulation steps |
| `--lr_scheduler` | cosine | schedule type |
| `--lr_warmup_steps` | 100 | warmup steps |
| `--max_grad_norm` | 1.0 | gradient clip norm |
| `--snr_gamma` | 5.0 | min-SNR cap (0 = off) |
| `--noise_offset` | 0.05 | contrast/noise-offset trick |
| `--ema_decay` | 0.999 | EMA decay |
| `--save_ema` | off | write EMA LoRA copies |
| `--resume_from` | None | checkpoint dir or `latest` |
| `--checkpointing_steps` | 500 | checkpoint interval (steps) |
| `--keep_last` | 3 | checkpoints to keep |
| `--validation_steps` | 500 | sample-image interval (0 = off) |
| `--num_val_images` | 3 | samples per validation |
| `--log_every` | 10 | metric log interval |
| `--log_with` | none | `tensorboard` / `wandb` / `none` |
| `--seed` | 42 | RNG seed |

## C.2 Key formulas

- **Forward diffusion (train & eval):** `noisy = √ᾱₜ · x₀ + √(1−ᾱₜ) · ε`, ε ~ N(0,I) — `noise_scheduler.add_noise`.
- **Loss:** per-sample MSE between predicted and true ε, weighted by `min(SNR, γ)/SNR` when `snr_gamma > 0`, where `SNR(t) = ᾱₜ/(1−ᾱₜ)`.
- **Latent sampling:** `x₀ = mean + std · z`, z ~ N(0,I) (re-sampled every step from the cached VAE posterior).
- **Noise offset:** `ε ← ε + 0.05 · N(0, I)` broadcast per channel `[B, C, 1, 1]`.
- **SDXL conditioning:** `prompt_embeds = cat(CLIP-L penultimate, CLIP-G penultimate)` → `[77, 2048]`; `pooled = CLIP-G text_embeds` → `[1280]`; `time_ids = [oh, ow, top, left, res, res]`.
- **Effective batch:** `batch_size × grad_accum × gpus` (default `1 × 4 × 1 = 4`); `max_train_steps` counts these.
- **EMA:** `θ_ema ← decay·θ_ema + (1−decay)·θ` with bias correction (`use_num_updates=True`).



