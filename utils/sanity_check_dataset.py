#!/usr/bin/env python
"""
sanity_check_dataset.py - CLIP-based caption quality report (report only).

Adapted per AGENTS.md (Section 4.4). The previous version expected an older
schema with REQUIRED_FIELDS (brand / objective / audience / theme), crashed on
captions longer than 77 tokens, and wrote cleaned files into the training data.

This version:

  * Accepts the trainer's caption format: a JSON list of
    {"file_name", "caption"} (or the older wrapper {"samples": [...]}).
    The old brand / objective / audience / theme fields are gone.
  * Calls ``clip.tokenize(..., truncate=True)`` so captions > 77 tokens are
    truncated for scoring instead of raising. Their real BPE-token length is
    still counted and reported separately.
  * Runs as a report only: ``--dry-run`` prints everything and writes nothing,
    so it can never overwrite the training captions file.
  * Writes a hand-reviewable weak_captions.txt (only without --dry-run).

Usage
-----
  python utils/sanity_check_dataset.py --json ./data/captions_new_v2.json --image-dir ./data/images_new
  python utils/sanity_check_dataset.py --dry-run --threshold 0.3

Requires: clip, torch, pillow, tqdm (dataset helpers, see AGENTS.md install).
"""
import argparse
import json
import os

import torch
from PIL import Image
from tqdm import tqdm


def load_clip():
    try:
        import clip
    except ImportError as e:
        raise SystemExit(
            "clip is required to run this scorer (pip install clip). "
            "It is an optional dataset helper - the trainer does not need it."
        ) from e
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP ViT-B/32 on {device}...")
    model, preprocess = clip.load("ViT-B/32", device=device)
    return clip, model, preprocess, device


def load_samples(path):
    """Accept list or wrapper dict, mirroring the trainer's loader."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    if isinstance(data, list):
        return [s for s in data if isinstance(s, dict)]
    if isinstance(data, dict):  # older dict keyed by file_name
        return [{"file_name": k, "caption": v.get("caption", "")}
                for k, v in data.items()]
    raise ValueError(f"{path}: unexpected JSON shape ({type(data).__name__})")


def count_bpe_tokens(clip, caption):
    """Real BPE token count (before any truncation); word count as fallback."""
    try:
        return len(clip._tokenizer.encode(caption))
    except Exception:
        return len(caption.split())


def compute_clip_score(clip, model, preprocess, device, image_path, caption):
    try:
        image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
        text = clip.tokenize([caption], truncate=True).to(device)
        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(text)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            score = (image_features @ text_features.T).item()
        return round(score, 4)
    except Exception as e:
        print(f"[CLIP ERROR] {image_path}: {e}")
        return -1.0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--json", default="./data/captions_new_v2.json",
                   help="caption file in trainer format (list or {'samples': [...]})")
    p.add_argument("--image-dir", default="./data/images_new")
    p.add_argument("--out", default="weak_captions.txt",
                   help="report file (not written with --dry-run)")
    p.add_argument("--threshold", type=float, default=0.25,
                   help="CLIP score below this marks a weak caption")
    p.add_argument("--dry-run", action="store_true",
                   help="print the report, write nothing")
    opts = p.parse_args()

    samples = load_samples(opts.json)
    if not samples:
        raise SystemExit(f"No samples in {opts.json}")
    clip, model, preprocess, device = load_clip()

    missing_images, empty, too_long = [], [], []
    weak, scores = [], []
    for s in tqdm(samples, desc="Scoring"):
        fname = s.get("file_name")
        caption = (s.get("caption") or "").strip()
        if not fname:
            missing_images.append(fname)  # record without a name
            continue
        if not caption:
            empty.append(fname)
            continue
        n_tok = count_bpe_tokens(clip, caption)
        if n_tok > 77:
            too_long.append((fname, n_tok))

        img_path = os.path.join(opts.image_dir, fname)
        if not os.path.exists(img_path):
            missing_images.append(fname)
            continue

        score = compute_clip_score(clip, model, preprocess, device, img_path, caption)
        scores.append(score)
        if score < opts.threshold:
            weak.append((fname, score, caption))

    # ---- report ------------------------------------------------------------ #
    lines = []
    lines.append("# weak_captions report - review these by hand and fix or drop them")
    lines.append(f"# threshold: CLIP score < {opts.threshold}")
    lines.append(f"# total samples: {len(samples)} | scored: {len(scores)} | "
                 f"empty: {len(empty)} | missing images: {len(missing_images)} | "
                 f">77 tokens: {len(too_long)} | weak: {len(weak)}")
    lines.append("")
    for fname, score, cap in weak:
        lines.append(f"{fname} [{score}]: {cap}")
    lines.append("")
    if too_long:
        lines.append("# captions longer than 77 CLIP tokens (truncated for scoring):")
        for fname, n_tok in too_long:
            lines.append(f"{fname} [{n_tok} tokens]")

    report = "\n".join(lines)
    if opts.dry_run:
        print(report)
        print("\n[dry-run] nothing written.")
        return

    with open(opts.out, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    if scores:
        mean = sum(scores) / len(scores)
        print(f"\nMean CLIP score: {mean:.4f} | min {min(scores):.4f} | max {max(scores):.4f}")
    print(f"\nTotal: {len(samples)} | scored {len(scores)} | empty {len(empty)} | "
          f"missing images {len(missing_images)} | >77 tokens {len(too_long)} | "
          f"weak (< {opts.threshold}) {len(weak)}")
    print(f"Report written to {opts.out}")


if __name__ == "__main__":
    main()
