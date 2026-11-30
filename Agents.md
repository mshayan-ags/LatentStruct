```markdown
# SDXL Real-Estate Flyer LoRA — Training Pipeline

A single-GPU training pipeline for a real-estate flyer image generator.
**SDXL base 1.0 + Canny ControlNet (SDXL) + LoRA**, with cached latents and text embeddings,
real validation, EMA, checkpointing, and MongoDB run logging.

---

## 1. What this project trains

| Component | Model | Notes |
|-----------|-------|-------|
| Base UNet | `stabilityai/stable-diffusion-xl-base-1.0` | Frozen, loaded in bf16 |
| ControlNet | `diffusers/controlnet-canny-sdxl-1.0` | Frozen, used under `no_grad` |
| LoRA | Injected into UNet `to_q / to_k / to_v / to_out.0 / ff.net.0.proj / ff.net.2` | rank 16, fp32 |
| Scheduler (train) | `DDPMScheduler` | ε-prediction |
| Scheduler (sample) | `EulerDiscreteScheduler` | used only in validation samples |

Inputs per sample: **image**, **caption**, **Canny edge map** (computed on the processed
image, so it always aligns). Output is a LoRA directory loadable with
`pipe.load_lora_weights(...)`.

Target VRAM: **~14–16 GB on a single GPU at 512 px, micro-batch 1, grad-accum 4**.
At 768 px it fits with grad-checkpointing on (already enabled).

---

## 2. Files and their status

| File | Status | Purpose |
|------|--------|---------|
| `scripts/train_image_gen_fixed.py` | **KEEP — main trainer** | Full training loop with all audit fixes |
| `scripts/load_config.py` | **KEEP** | Config loader (YAML/JSON + env overrides + type coercion) |
| `scripts/log_to_mongo.py` | **KEEP** | Best-effort Mongo logging + local JSONL fallback |
| `config.yaml` | **KEEP** | Training + path settings |
| `scripts/video_image_converter.py` | **FIX BEFORE USE** | Extracts frames from `1.mp4` … `11.mp4` |
| `scripts/dataset_generator.py` | **REWRITE** | BLIP/BLIP2 captioner — see §4 |
| `scripts/sanity_check_dataset.py` | **ADAPT** | CLIP-based caption quality report |
| `scripts/edge_image_map.py` | **DISCARD** | Produces 128×128 maps and uses the wrong VAE scale; the trainer computes edges itself |
| `scripts/text_enc_precompute.py` | **DISCARD** | Uses `last_hidden_state` and one tokenizer for both encoders; the trainer caches embeddings correctly |
| `scripts/resize_all_images.py` | **NEVER RUN** | Overwrites originals in place, non-recoverable |

---

## 3. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# core
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.30.* transformers==4.44.* accelerate==0.34.* peft==0.13.* \
            bitsandbytes==0.43.* torch-ema==0.3.* opencv-python pillow tqdm numpy

# config + logging
pip install pyyaml pymongo

# dataset helpers (only if you run the captioner / scorer)
pip install salesforce-lavis clip
```

> PyTorch 2.x with SDPA is preferred over xformers; the trainer does not use xformers.

---

## 4. Dataset preparation

### 4.1 Expected caption file format

The trainer reads a JSON file (path from `paths.captions_file`) in **either** of these shapes:

```json
[
  {"file_name": "v3_frame_00012.jpg", "caption": "modern luxury tower at golden hour, curved facade ..."},
  {"file_name": "v7_frame_00220.jpg", "caption": "residential lobby with marble floor and warm lighting ..."}
]
```

or the older wrapper form:

```json
{ "samples": [ {"file_name": "...", "caption": "..."} ] }
```

Every `file_name` must exist under `paths.image_dir`.

### 4.2 Frames from videos

`video_image_converter.py` works but has three problems that will hurt training:

1. Every video writes `frame_00000.jpg`, so flattening folders overwrites files.
2. Every 30th frame is nearly identical to the previous one — near-duplicate frames
   dominate the dataset and inflate the effective number of steps on the same content.
3. A random train/val split in the trainer mixes frames from the same video across
   sets, making val loss look artificially good.

Minimal fixes before running:

```python
# prefix with the video id, and skip blurry / near-duplicate frames
out_path = os.path.join(output_dir, f"v{i}_frame_{frame_id:05d}.jpg")
# after extraction: filter with a perceptual hash + Laplacian-variance blur check
```

For a **group-aware split**, later change the trainer to accept an optional
`--split_by_prefix` that groups `vN_*` filenames into train or val together.

### 4.3 Captions

The current `dataset_generator.py` produces captions like:

> "A cinematic depiction of a building, reflecting timeless design blended with modern urban living."

The `intro` and `ending` are chosen **independently of the image**, so half of every
caption is random noise. The model will learn to ignore it, but it also wastes capacity
and lengthens captions past the 77-token CLIP limit.

A correct captioner should:

- Use BLIP2's `visual_description` as the training caption (BLIP1's short caption is
  usually too generic).
- Optionally clean with a list of fixed domain phrases (`luxury`, `residential`,
  `golden hour`, `marble`, `facade`, …) but **only as trailing tokens**, not as a prefix
  the image cannot justify.
- Keep captions under ~60 tokens to stay inside CLIP's window.
- Never rename images in place.
- Run on **one** GPU (drop the `cuda:0` / `cuda:1` split).

Example minimal rewrite:

```python
caption_inputs = blip2_processor(images=image, text="describe this real-estate image in one detailed sentence:",
                                 return_tensors="pt").to("cuda:0")
caption = blip2_processor.decode(
    blip2_model.generate(**caption_inputs, max_new_tokens=80)[0],
    skip_special_tokens=True,
).strip()
record = {"file_name": file, "caption": caption}
```

### 4.4 CLIP score report (optional)

`sanity_check_dataset.py` is useful as a cleaning step but needs three fixes:

- Its `REQUIRED_FIELDS` (`brand`, `objective`, `audience`, `theme`) match an older
  format. Drop them and accept `file_name` + `caption`.
- `clip.tokenize(...)` raises on >77 tokens. Pass `truncate=True`.
- Wrap it in `--dry-run` so it never writes over the training captions file.

The output is a `weak_captions.txt` you can review by hand.

### 4.5 Do NOT run `edge_image_map.py` or `resize_all_images.py`

- `edge_image_map.py` produces 128×128 edge maps, but the SDXL Canny ControlNet
  expects **full-resolution** maps. It also hardcodes the wrong VAE scale
  (`0.18215`) and would produce latents mis-scaled for SDXL. The trainer now
  computes edges and latents itself, correctly.
- `resize_all_images.py` overwrites every image in place with a stretched square.
  There is no undo.

The trainer handles resize, crop, edge computation and latent encoding during its
one-time cache build.

---

## 5. Configuration

The trainer reads config from, in order: `$CONFIG_PATH`, then `./config.yaml`,
`./config.yml`, `./config.json`, then the same names next to `load_config.py`.

Minimal `config.yaml`:

```yaml
training:
  batch_size: 1
  grad_accum_steps: 4      # effective batch = 4
  epochs: 50
  learning_rate: 1.0e-4
  weight_decay: 0.01
  max_train_steps: 10000   # OPTIMIZER updates, not micro-batches
  patience: 5              # early-stopping patience on val loss

paths:
  captions_file: ./data/captions_new_v2.json
  image_dir: ./data/images_new
  output_dir: output
```

Override any single value from the shell:

```bash
TRAIN__LEARNING_RATE=3e-5 PATHS__OUTPUT_DIR=runs/exp3 python scripts/train_image_gen_fixed.py
```

### Not-in-config knobs (all CLI flags)

| Flag | Default | Effect |
|------|---------|--------|
| `--resolution` | `512` | 512 keeps VRAM low; 768 gives better quality |
| `--resize_mode` | `crop` | `crop` preserves aspect; `squash` = old behaviour |
| `--edge_source` | `compute` | `file` loads `<edges_dir>/<file_name>.pt` |
| `--rank` | `16` | LoRA rank; try 32 for a stronger domain shift |
| `--lora_dropout` | `0.0` | try `0.05` if overfitting |
| `--use_dora` | off | DoRA variant of LoRA |
| `--snr_gamma` | `5.0` | min-SNR loss weighting; `0` disables |
| `--noise_offset` | `0.05` | improves contrast, helps dark flyers |
| `--caption_dropout` | `0.1` | probability of empty caption, enables CFG |
| `--grad_accum` | `4` | overrides `training.grad_accum_steps` |
| `--lr_warmup_steps` | `100` | linear warmup before cosine |
| `--ema_decay` | `0.999` | `--save_ema` writes an EMA copy |
| `--save_ema` | off | write `final_ema/` and `best_ema/` |
| `--checkpointing_steps` | `500` | optimizer steps between checkpoints |
| `--validation_steps` | `500` | optimizer steps between sample images |
| `--keep_last` | `3` | prune older checkpoints |
| `--resume_from` | `None` | `latest` or a specific checkpoint dir |
| `--log_with` | `none` | `tensorboard` or `wandb` |
| `--seed` | `42` | full RNG seed |

---

## 6. Training

### 6.1 Fresh run

```bash
python scripts/train_image_gen_fixed.py --save_ema
```

First run does a one-off **cache build**:

- Resizes each image, computes its edge map.
- Encodes both the latents (mean + std of the VAE posterior) and the two text
  embeddings (penultimate CLIP-L and CLIP-G, plus pooled CLIP-G).
- Saves them to `output/cache_r512_crop_compute.pt`.
- Then unloads the VAE and both text encoders from GPU.

Subsequent runs reuse the cache unless the captions file, resolution, resize mode
or edge source changed. Force a rebuild with `--rebuild_cache`.

### 6.2 First-run smoke test

Exercise every code path in ~2 minutes:

```bash
python scripts/train_image_gen_fixed.py \
    --max_train_steps_cli 20 \
    --checkpointing_steps 10 \
    --validation_steps 10
```

Then confirm `--resume_from latest` works:

```bash
python scripts/train_image_gen_fixed.py --resume_from latest
```

If both pass, launch the full run.

### 6.3 What to expect

- Step 1 completes in about **1.2–1.8 s** on an A10G / 4090 at 512 px, micro-batch 1,
  bf16, with the frozen ControlNet.
- First 50 steps: `train_loss` will be ~0.9–1.1.
- After ~500 steps with min-SNR and noise offset: ~0.15–0.35 depending on data.
- Validation loss should track training loss closely; a widening gap is overfitting
  (raise `--lora_dropout`, lower LR, or stop earlier).
- Sample images in `output/samples/step000500_*.png` will show edge map | generated
  side by side. **The Canny structure should be visibly respected.** If it isn't,
  the ControlNet is not being conditioned — check `--controlnet_scale` (default 1.0)
  and confirm `edge_source` is `compute`.

### 6.4 Learning rate

LoRA on SDXL typically wants **1e-4** (config default). Anything below 5e-5 will
converge very slowly; the trainer prints a note if it sees one.

### 6.5 Effective batch

`batch_size × grad_accum_steps × num_gpus`. This is `1 × 4 × 1 = 4` with default
config. `max_train_steps` counts these effective batches, so 10000 steps = 40000
images seen.

---

## 7. Monitoring

### 7.1 TensorBoard

```bash
python scripts/train_image_gen_fixed.py --log_with tensorboard
tensorboard --logdir output/logs
```

Logged: `train_loss` (per `log_every`), `lr`, `epoch_train_loss`, `val_loss`.

### 7.2 Weights & Biases

```bash
python scripts/train_image_gen_fixed.py --log_with wandb
```

### 7.3 Samples

`--validation_steps N` writes `output/samples/step{N:06d}_{i}.png` — one panel per
held-out sample, showing the edge map and the generated image side by side.

Generation uses `EulerDiscreteScheduler`, 25 steps, CFG 5.0. It is wrapped in
`try/except`: a generation failure logs a warning and does not stop training.

### 7.4 MongoDB run log

At the end of training, `log_training_run(...)` inserts a record with:

- model name, dataset name, final loss, step count
- hostname, user, platform, python version, git commit
- GPU name and count
- UTC timestamp

Connection settings via env vars:

```bash
export MONGO_URI="mongodb://user:pass@host:27017"   # default localhost
export MONGO_DB="ml_training"
export MONGO_COLLECTION="training_runs"
export MONGO_DISABLE=1                              # skip DB, log locally only
```

Every run is also appended to `runs_log.jsonl` in the working directory **before**
the Mongo insert, so a DB outage never loses a record.

---

## 8. Checkpoints and resume

### 8.1 What a checkpoint contains

Each `output/checkpoint-<step>/` directory holds:

- LoRA weights in **PEFT** format (`adapter_model.bin`, `adapter_config.json`)
- LoRA weights in **diffusers** format (`pytorch_lora_weights.safetensors`), so
  `pipe.load_lora_weights(dir)` works without conversion
- `state.pt`: LoRA params, optimizer state, LR scheduler state, EMA state,
  `global_step`, `epoch`, `best_val`, `wait`

The base model is never saved — only LoRA deltas.

`--keep_last 3` prunes older `checkpoint-*` directories automatically. A
`state.pt` is written atomically (`state.pt.tmp` → `state.pt`), so a mid-write
crash can never leave a half-valid checkpoint.

### 8.2 Resume

```bash
python scripts/train_image_gen_fixed.py --resume_from latest --save_ema
python scripts/train_image_gen_fixed.py --resume_from output/checkpoint-2500
```

A missing `state.pt` raises `FileNotFoundError` instead of silently starting fresh.

**Resume is only meaningful within one dataset/preprocessing version.** If you
change the captions file, resolution, or edge source, retrain from scratch.

### 8.3 Ctrl-C

`SIGINT` is caught. State is written before exit, `--resume_from latest` picks it
up on the next run.

---

## 9. Output layout

After a full run:

```
output/
├── cache_r512_crop_compute.pt       # one-off latent/embedding cache (a few hundred MB)
├── checkpoint-00500/                # last N kept
│   ├── adapter_model.bin            # PEFT
│   ├── adapter_config.json
│   ├── pytorch_lora_weights.safetensors
│   └── state.pt                     # training state
├── final/                           # LoRA weights (raw)
├── final_ema/                       # LoRA weights (EMA-averaged, if --save_ema)
├── best/                            # best val loss
├── best_ema/                        # best val loss, EMA (if --save_ema)
├── samples/                         # validation images
│   └── step000500_0.png
└── logs/                            # tensorboard / wandb run dirs

runs_log.jsonl                       # local log of every training run
```

---

## 10. Inference with the trained LoRA

```python
import torch
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel, EulerDiscreteScheduler
from diffusers.utils import load_image
from PIL import Image
import cv2, numpy as np

controlnet = ControlNetModel.from_pretrained(
    "diffusers/controlnet-canny-sdxl-1.0", torch_dtype=torch.bfloat16,
)
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet, torch_dtype=torch.bfloat16, variant="fp16",
).to("cuda")
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

# Load the trained LoRA
pipe.load_lora_weights("output/final")   # or "output/best" or "output/final_ema"
pipe.fuse_lora(lora_scale=1.0)

# Prepare a Canny edge map at the same resolution the trainer used
img = load_image("reference_flyer.jpg").resize((512, 512))
edges = cv2.Canny(np.array(img.convert("L")), 100, 200)
edges_rgb = Image.fromarray(edges).convert("RGB")

out = pipe(
    prompt="luxury residential tower at golden hour, curved glass facade, palm-lined boulevard",
    negative_prompt="blurry, low quality, watermark, text artifacts",
    image=edges_rgb,
    height=512, width=512,
    num_inference_steps=30,
    guidance_scale=5.0,
    controlnet_conditioning_scale=0.9,
).images[0]
out.save("generated.png")
```

**Set `controlnet_conditioning_scale` between 0.7 and 1.0.** Lower values give the
LoRA more freedom but the edges less of a say; use the sample images from training
as your guide.

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `RuntimeError: No usable samples after preprocessing` | every image errored in `build_cache` | read the `[skip]` lines; usually a bad `edges_dir` or a corrupt image |
| `FileNotFoundError: Edge file not found` | `--edge_source file` but `<edges_dir>/<name>.pt` is missing | use `--edge_source compute` |
| `ValueError: Edge map has a different aspect ratio` | precomputed edges are square but image is not, in `crop` mode | use `--resize_mode squash`, or precompute edges at native aspect |
| OOM at first step | resolution too high or another process holds VRAM | drop `--resolution 512`, ensure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `nvidia-smi` |
| Loss becomes `nan` and aborts after 20 batches | LR too high, or mixed precision instability | lower `--learning_rate` to `5e-5`, ensure `--snr_gamma 5` |
| Sample images ignore the edge map | `controlnet_conditioning_scale` too low, or ControlNet not loaded | check the printed log; confirm no `[warn] sample generation failed` appeared |
| Generated images from the LoRA look nothing like the base model | LoRA overfit on a small dataset | reduce `--rank`, add `--lora_dropout 0.05`, use `final_ema` instead of `final` |
| Validation loss stops improving at epoch 3 | dataset too small or LR too high | early stopping is doing its job; try a smaller rank or larger dataset |
| `[log_to_mongo] MongoDB unavailable` | DB not reachable | set `MONGO_DISABLE=1` or fix `MONGO_URI`; the run is still in `runs_log.jsonl` |
| `ImportError: PyYAML is not installed` | config is YAML but PyYAML missing | `pip install pyyaml`, or use `config.json` |
| Captions silently truncated | caption > 77 CLIP tokens | shorten captions; the trainer truncates at `tok.model_max_length` |

---

## 12. Known limitations

- **Resolution.** Default is 512 px. SDXL natively trains at 1024; 512 saves ~10 GB
  of VRAM but caps detail. A future upgrade is aspect-ratio bucketing at 768/1024.
- **No long-prompt handling.** Captions longer than 77 tokens are truncated, not
  chunked. Flyer text descriptions can exceed that — keep captions tight.
- **No text-rendering fidelity.** Canny conditioning helps with layout, but the LoRA
  will still produce garbled characters where the original flyers had text. This is
  a property of SDXL, not of the training pipeline. If you need legible typography
  you must add a text-rendering pass (e.g. layered compositing) downstream.
- **Validation split is random by image**, not by video or project group. If your
  images come from a handful of videos, frames from the same video will appear in
  both train and val. Consider adding `--split_by_prefix` later.
- **No FID / CLIP-score validation.** Only pixel MSE on a held-out set. This is fine
  for early stopping but does not measure visual quality.
- **Only one ControlNet.** Depth, layout, brand-colour conditioning are not wired in.
  If you need them later, add one at a time and re-validate — do not port code from
  the discarded `edge_image_map.py`.

---

## 13. Recommended next steps

If you want a leaner, larger-scale dataset from your 11 videos:

1. Rewrite `video_image_converter.py` with:
   - `vN_frame_XXXXX.jpg` naming.
   - Perceptual-hash deduplication (e.g. `imagehash.phash`, `threshold=5`).
   - Laplacian-variance blur filter (drop frames with variance < 80).
   - A `--split_by video` option that writes train/val file lists.
2. Rewrite `dataset_generator.py` to:
   - Use BLIP2 only (BLIP1 adds noise).
   - Use only the generated description, no random intro/ending.
   - Never rename files.
   - Run on a single GPU.
3. Rerun `sanity_check_dataset.py` (with the fixes in §4.4) as a **report only**.
4. Only then rebuild the training cache and launch.

Each of the above is a 30–60 line change and does not touch the trainer.

---

## 14. Environment variables

| Variable | Default | Used by |
|----------|---------|---------|
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | torch (set by trainer) |
| `CONFIG_PATH` | — | `load_config.py` |
| `TRAIN__*` | — | per-key training override |
| `PATHS__*` | — | per-key path override |
| `MONGO_URI` | `mongodb://localhost:27017` | `log_to_mongo.py` |
| `MONGO_DB` | `ml_training` | `log_to_mongo.py` |
| `MONGO_COLLECTION` | `training_runs` | `log_to_mongo.py` |
| `MONGO_DISABLE` | unset | skip DB insert if `1`/`true`/`yes` |
| `RUN_LOG_FALLBACK` | `runs_log.jsonl` | local fallback path |
| `PYTHONIOENCODING` | — | set to `utf-8` on Windows to avoid emoji crashes |
```