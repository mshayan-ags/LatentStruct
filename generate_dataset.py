#!/usr/bin/env python
"""
generate_dataset.py - end-to-end dataset generation for the SDXL flyer LoRA.

Chains the three utils scripts in the order recommended by AGENTS.md (Section 13):

    video_image_converter.py  1.mp4..11.mp4  ->  clean frames in data/images_new
    dataset_generator.py      frames         ->  BLIP2 captions (data/captions_new_v2.json)
    sanity_check_dataset.py    captions      ->  weak_captions report (report only)

The source videos are copied from a source folder into data/videos/ as 1.mp4 ..
N.mp4 (the trainer docs assume that naming). By default the N largest unique
videos are chosen so the richest content wins.

Steps can be skipped individually so a re-run after a crash only redoes what is
missing (frame extraction is idempotent-ish, captioning resumes via --resume).

Usage
-----
  python generate_dataset.py
  python generate_dataset.py --videos-source "C:/Users/a/Downloads" --num-videos 11
  python generate_dataset.py --skip-extract --skip-caption   # report only
  python generate_dataset.py --dry-run                       # print the plan, do nothing
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
UTILS = os.path.join(ROOT, "utils")

DEFAULTS = {
    "videos_source": "C:/Users/a/Downloads",
    "videos_out": os.path.join(ROOT, "data", "videos"),
    "image_dir": os.path.join(ROOT, "data", "images_new"),
    "captions_out": os.path.join(ROOT, "data", "captions_new_v2.json"),
    "report_out": os.path.join(ROOT, "data", "weak_captions.txt"),
    "num_videos": 11,
}


def run(cmd, step):
    print(f"\n=== {step} ===")
    print("$ " + " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(f"[generate_dataset] {step} failed with exit code "
                         f"{proc.returncode} after {dt:.1f}s")
    print(f"--- {step} done in {dt:.1f}s ---")
    return proc


def pick_videos(source, num, filter_re=None, max_size_mb=50):
    """Return the N largest unique videos under `source` (recursive).

    filter_re  - optional regex; only filenames matching it are candidates.
    max_size_mb- candidates larger than this are skipped (filters out long
                 meeting recordings / screen captures, keeps short reels).
    """
    if os.path.isdir(source):
        cands = []
        for root, _dirs, files in os.walk(source):
            for f in files:
                if not f.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                    continue
                if filter_re and not re.search(filter_re, f, re.IGNORECASE):
                    continue
                p = os.path.join(root, f)
                size = os.path.getsize(p)
                if size > max_size_mb * 1024 * 1024:
                    continue
                cands.append((size, p))
        cands = sorted(cands, reverse=True)  # largest first
        seen = set()
        picked = []
        for size, path in cands:
            key = (os.path.basename(path), size)
            if key in seen:
                continue
            seen.add(key)
            picked.append(path)
            if len(picked) >= num:
                break
        if not picked:
            raise SystemExit(f"[generate_dataset] no videos match under {source}")
        return picked
    # explicit list
    missing = [v for v in source.split(",") if v and not os.path.exists(v)]
    if missing:
        raise SystemExit(f"[generate_dataset] videos not found: {missing}")
    return [v for v in source.split(",") if v]


def copy_videos(picked, videos_out, dry_run):
    os.makedirs(videos_out, exist_ok=True)
    copied = []
    for i, src in enumerate(picked, start=1):
        dst = os.path.join(videos_out, f"{i}.mp4")
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            copied.append(dst)
            continue
        if dry_run:
            print(f"  would copy {os.path.basename(src)} -> {dst}")
            copied.append(dst)
            continue
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--videos-source", default=DEFAULTS["videos_source"],
                   help="folder with the source videos (or a comma-separated list)")
    p.add_argument("--num-videos", type=int, default=DEFAULTS["num_videos"],
                   help="how many videos to use (largest first, deduped)")
    p.add_argument("--videos-filter",
                   default="Metropolis|Signature|reel",
                   help="regex; only matching filenames are considered ('' disables)")
    p.add_argument("--max-size-mb", type=float, default=50,
                   help="skip candidates larger than this (filters out recordings)")
    p.add_argument("--videos-out", default=DEFAULTS["videos_out"])
    p.add_argument("--image-dir", default=DEFAULTS["image_dir"])
    p.add_argument("--captions-out", default=DEFAULTS["captions_out"])
    p.add_argument("--report-out", default=DEFAULTS["report_out"])
    p.add_argument("--every-n", type=int, default=30)
    p.add_argument("--min-laplacian", type=float, default=80)
    p.add_argument("--phash-threshold", type=int, default=5)
    p.add_argument("--skip-extract", action="store_true")
    p.add_argument("--skip-caption", action="store_true")
    p.add_argument("--skip-report", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    opts = p.parse_args()

    plan = {
        "videos_source": opts.videos_source,
        "num_videos": opts.num_videos,
        "image_dir": opts.image_dir,
        "captions_out": opts.captions_out,
    }
    print("Plan:")
    for k, v in plan.items():
        print(f"  {k}: {v}")

    # ---- 0. pick + copy videos ------------------------------------------- #
    filter_re = None
    if opts.videos_filter:
        filter_re = opts.videos_filter
    picked = pick_videos(opts.videos_source, opts.num_videos, filter_re=filter_re,
                         max_size_mb=opts.max_size_mb)
    print(f"\nPicked {len(picked)} source videos:")
    for v in picked:
        print(f"  {os.path.basename(v)}")
    copied = copy_videos(picked, opts.videos_out, opts.dry_run)
    print(f"Videos ready in {opts.videos_out}: {len(copied)}")

    if opts.dry_run:
        print("\n[dry-run] stopping before running the pipeline.")
        return

    # ---- 1. extract frames ------------------------------------------------ #
    if not opts.skip_extract:
        videos_glob = os.path.join(opts.videos_out, "*.mp4")
        run([
            sys.executable, os.path.join(UTILS, "video_image_converter.py"),
            "--videos", videos_glob,
            "--output-dir", opts.image_dir,
            "--every-n", str(opts.every_n),
            "--min-laplacian", str(opts.min_laplacian),
            "--phash-threshold", str(opts.phash_threshold),
            "--split", "video",
            "--val-fraction", "0.2",
        ], "extract frames")
    else:
        print("Skipping frame extraction (--skip-extract).")

    # ---- 2. BLIP2 captions ------------------------------------------------ #
    if not opts.skip_caption:
        run([
            sys.executable, os.path.join(UTILS, "dataset_generator.py"),
            "--image-dir", opts.image_dir,
            "--out", opts.captions_out,
            "--resume",
        ], "generate captions (BLIP2)")
    else:
        print("Skipping caption generation (--skip-caption).")

    # ---- 3. sanity report -------------------------------------------------- #
    if not opts.skip_report:
        run([
            sys.executable, os.path.join(UTILS, "sanity_check_dataset.py"),
            "--json", opts.captions_out,
            "--image-dir", opts.image_dir,
            "--out", opts.report_out,
        ], "CLIP caption report")
    else:
        print("Skipping sanity report (--skip-report).")

    # ---- summary ----------------------------------------------------------- #
    summary = {
        "videos": len(copied),
        "image_dir": opts.image_dir,
        "captions": opts.captions_out,
        "report": opts.report_out,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if os.path.exists(opts.captions_out):
        with open(opts.captions_out, "r", encoding="utf-8") as f:
            summary["n_captions"] = len(json.load(f))
    with open(os.path.join(ROOT, "data", "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n" + json.dumps(summary, indent=2))
    print("\nDataset generated. Next: point config.yaml at these paths and train.")


if __name__ == "__main__":
    main()
