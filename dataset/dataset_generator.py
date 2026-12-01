#!/usr/bin/env python
"""
dataset_generator.py - caption real-estate frames with BLIP2 only.

Rewrite per AGENTS.md (Section 4.3). The previous version built captions like
"A cinematic depiction of a building, reflecting timeless design ..." where the
intro and ending were chosen independently of the image - half of every caption
was random noise, wasting CLIP capacity and pushing captions past 77 tokens.

This version:

  * Uses only BLIP2's ``visual_description`` as the training caption (BLIP1's
    short caption is usually too generic and only adds noise).
  * Never renames images in place.
  * Runs on a single GPU (cuda:0 when available, else CPU).
  * Keeps captions inside the CLIP window: generate with ``max_new_tokens=80``
    and truncate to ~60 tokens as a safety net.
  * Optionally appends a fixed domain phrase with ``--trailing-tags`` - but ONLY
    as trailing tokens, never as a prefix the image cannot justify.

Output matches the trainer format - a JSON list:

    [{"file_name": "...", "caption": "..."}]

Usage
-----
  python utils/dataset_generator.py --image-dir ./data/images_new --out ./data/captions_new_v2.json
  python utils/dataset_generator.py --resume          # skip files already in --out
  python utils/dataset_generator.py --trailing-tags "luxury residential architecture"

Requires: transformers (BLIP2), torch, pillow, tqdm.
"""
import argparse
import json
import os

import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
    Blip2ForConditionalGeneration,
    Blip2Processor,
    BlipForConditionalGeneration,
    BlipProcessor,
)

PROMPT = "describe this real-estate image in one detailed sentence:"

FALLBACK_CAPTION = "modern real estate architecture"


def pick_device(requested):
    if requested and requested != "auto":
        return torch.device(requested)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(model_name, device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Loading {model_name} on {device} ({dtype})...")
    is_blip2 = "blip2" in model_name.lower()
    if is_blip2:
        processor = Blip2Processor.from_pretrained(model_name)
        model = Blip2ForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device).eval()
    else:  # BLIP1 (base / large)
        processor = BlipProcessor.from_pretrained(model_name)
        model = BlipForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device).eval()
    return processor, model, is_blip2


def clean_caption(raw, prompt):
    """Strip the prompt echo (BLIP2 occasionally repeats it) and whitespace."""
    cap = (raw or "").strip()
    if prompt and cap.lower().startswith(prompt.lower()):
        cap = cap[len(prompt):].lstrip(" .,:;-")
    return " ".join(cap.split())


def truncate_tokens(caption, max_tokens):
    """Hard cap on words as a rough CLIP-token budget (~word-per-token)."""
    words = caption.split()
    if len(words) <= max_tokens:
        return caption
    return " ".join(words[:max_tokens]).rstrip(" .,:;-")


def append_trailing_tags(caption, tags, max_tokens):
    """Append fixed domain phrases as trailing tokens only, within the budget."""
    words = caption.split()
    for tag in tags:
        extra = tag.split()
        if len(words) + len(extra) + 1 > max_tokens:
            continue  # skip tags that would overflow the CLIP window
        caption = f"{caption.rstrip(' .,:;-')}, {tag}"
        words = caption.split()
    return caption


def load_existing(out_path):
    """Return {file_name: record} for resume, {} when the file is absent."""
    if not os.path.exists(out_path):
        return {}
    with open(out_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    return {d.get("file_name"): d for d in data if isinstance(d, dict) and d.get("file_name")}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image-dir", default="./data/images_new")
    p.add_argument("--out", default="./data/captions_new_v2.json")
    p.add_argument("--model", default="Salesforce/blip2-opt-2.7b")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--max-caption-tokens", type=int, default=60)
    p.add_argument("--trailing-tags", nargs="*", default=[],
                   help="fixed domain phrases appended as trailing tokens, e.g. "
                        "--trailing-tags 'luxury residential architecture'")
    p.add_argument("--device", default="auto", help="auto, cuda:0, cpu, ...")
    p.add_argument("--resume", action="store_true",
                   help="skip file_names already present in --out")
    opts = p.parse_args()

    image_dir = opts.image_dir
    if not os.path.isdir(image_dir):
        raise SystemExit(f"Image dir not found: {image_dir}")
    files = sorted(
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not files:
        raise SystemExit(f"No images found in {image_dir}")

    existing = load_existing(opts.out) if opts.resume else {}
    if opts.resume:
        todo = [f for f in files if f not in existing]
        print(f"Resume: {len(existing)} already captioned, {len(todo)} to do")
    else:
        todo = files
    if not todo:
        print("Nothing to do - every image is already captioned.")
        return

    device = pick_device(opts.device)
    processor, model, is_blip2 = load_model(opts.model, device)

    records, skipped = list(existing.values()), 0
    for file in tqdm(todo, desc="Captions"):
        try:
            image = Image.open(os.path.join(image_dir, file)).convert("RGB")
            if image.getbbox() is None:
                skipped += 1
                continue  # blank image

            if is_blip2:
                inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=opts.max_new_tokens)
                raw = processor.decode(out[0], skip_special_tokens=True)
                caption = clean_caption(raw, PROMPT)
            else:
                inputs = processor(images=image, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=opts.max_new_tokens)
                raw = processor.decode(out[0], skip_special_tokens=True).strip()
                caption = " ".join(raw.split())

            caption = truncate_tokens(caption, opts.max_caption_tokens)
            caption = append_trailing_tags(caption, opts.trailing_tags,
                                           opts.max_caption_tokens)
            if not caption:
                caption = FALLBACK_CAPTION

            records.append({"file_name": file, "caption": caption})
            print(f"  {file} => {caption[:110]}", flush=True)
        except Exception as e:
            skipped += 1
            print(f"[skip] {file}: {e}")

    out_path = opts.out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    long = [r for r in records if len(r["caption"].split()) > opts.max_caption_tokens]
    print(f"\nSaved {len(records)} captions to {out_path} ({skipped} skipped).")
    if long:
        print(f"[warn] {len(long)} captions still exceed {opts.max_caption_tokens} words - "
              f"raise --max-caption-tokens or shorten them manually.")


if __name__ == "__main__":
    main()
