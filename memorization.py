#!/usr/bin/env python
"""memorization.py - nearest-training-frame similarity of the held-out test
frames (reviewer item: use 95th percentile, not 99th, and report per-property
fractions).

For each of the 55 held-out test images, computes the maximum CLIP ViT-B/32
cosine similarity to the 59 training images. High values indicate the test
domain is close to training (pre-training contamination / memorization
pressure), which is a first-order confound for the adapter comparison.

Outputs:
  * 95th and 99th percentiles of max-similarity over the 55 test frames
  * per-property mean and 95th-percentile of max-similarity (3 properties)
  * fraction of test frames with max-similarity > 0.9 / > 0.95

Writes results_template.json -> dataset.memorization.

Usage
-----
  python memorization.py --results results_template.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_HOME", os.path.join(_ROOT, ".torch_cache"))
_CLIP_CACHE = os.path.join(_ROOT, ".clip_cache")
TEST_PROPS = ["ain_dubai", "downtown_dubai", "dubai_marina"]
TRAIN_PROPS = ["burj_al_arab", "burj_khalifa", "cayan_tower", "dubai_frame",
               "emirates_towers", "jumeirah_beach", "princess_tower"]


def load_captions(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    return data


def prop_of(fname, manifest):
    return (manifest or {}).get(fname) or fname.split("_")[0]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--captions", default="data/captions.json")
    p.add_argument("--image-dir", default="data/images")
    p.add_argument("--manifest", default="data/images/manifest.json")
    p.add_argument("--results", default="results_template.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opts = p.parse_args()

    import clip
    model, pre = clip.load("ViT-B/32", device=opts.device, download_root=_CLIP_CACHE)

    captions = load_captions(opts.captions)
    manifest = None
    if os.path.isfile(opts.manifest):
        with open(opts.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    def enc(fname):
        img = Image.open(os.path.join(opts.image_dir, fname)).convert("RGB")
        x = pre(img).unsqueeze(0).to(opts.device)
        with torch.no_grad():
            e = model.encode_image(x)
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()[0]

    train_files = [r["file_name"] for r in captions
                   if prop_of(r["file_name"], manifest) in TRAIN_PROPS]
    test_files = [r["file_name"] for r in captions
                  if prop_of(r["file_name"], manifest) in TEST_PROPS]
    print(f"train frames: {len(train_files)}, test frames: {len(test_files)}")

    E_tr = np.stack([enc(f) for f in train_files])
    per_prop, max_sim = {}, []
    for f in test_files:
        pr = prop_of(f, manifest)
        sim = (E_tr @ enc(f)).max()
        max_sim.append(float(sim))
        per_prop.setdefault(pr, []).append(float(sim))
    max_sim = np.array(max_sim)

    out = {
        "n_test_frames": len(test_files),
        "n_train_frames": len(train_files),
        "p50": float(np.percentile(max_sim, 50)),
        "p95": float(np.percentile(max_sim, 95)),
        "p99": float(np.percentile(max_sim, 99)),
        "max": float(max_sim.max()),
        "frac_gt_0.90": float((max_sim > 0.90).mean()),
        "frac_gt_0.95": float((max_sim > 0.95).mean()),
        "per_property": {pr: {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)),
                              "n": len(v)} for pr, v in per_prop.items()},
        "note": "max CLIP ViT-B/32 cosine similarity of each held-out test frame "
                "to its nearest training frame; high p95 indicates test/train "
                "domain overlap (pre-training contamination confound)",
    }
    print(json.dumps(out, indent=2))

    if opts.results and os.path.isfile(opts.results):
        with open(opts.results, "r", encoding="utf-8") as f:
            results = json.load(f)
        results["dataset"]["memorization"] = out
        with open(opts.results, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"wrote dataset.memorization to {opts.results}")


if __name__ == "__main__":
    sys.exit(main())
