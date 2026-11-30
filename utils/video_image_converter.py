#!/usr/bin/env python
"""
video_image_converter.py - extract clean, de-duplicated frames from project videos.

Rewrite per AGENTS.md (Sections 4.2 / 13) so the frames are actually usable for
training. The previous version had three problems:

  1. Every video wrote `frame_00000.jpg`, so flattening the per-video folders
     silently overwrote files.
  2. Every Nth frame of a slow pan is nearly identical to the previous one, so
     near-duplicate frames dominated the dataset and inflated the effective
     number of steps on the same content.
  3. The trainer's random train/val split mixed frames from the same video
     across both sets, making validation loss look artificially good.

Fixes implemented here:

  * Output files are named  v<id>_frame_XXXXX.jpg  (video id prefix), so names
    never collide when folders are flattened.
  * Near-duplicate frames are dropped with a perceptual hash
    (``imagehash.phash``, hamming threshold, default 5) - both against the
    previous accepted frame of the same video and against a rolling window of
    recently accepted frames (catches cross-video repeats too).
  * Blurry frames are dropped with a Laplacian-variance check
    (default: variance < 80 is rejected).
  * ``--split video`` groups whole videos into train.txt / val.txt, so every
    frame of a video ends up in the same split.

Usage
-----
  python utils/video_image_converter.py
  python utils/video_image_converter.py --output-dir ./data/images_new --split video --val-fraction 0.2
  python utils/video_image_converter.py --videos "1.mp4,2.mp4,3.mp4" --dry-run

Requires: opencv-python, pillow, imagehash (``pip install imagehash``).
"""
import argparse
import json
import os
import random
import re

import cv2
from PIL import Image


def _load_imagehash():
    """imagehash is an optional dependency - load lazily with a clear error."""
    try:
        import imagehash
        return imagehash
    except ImportError as e:
        raise ImportError(
            "imagehash is required for near-duplicate filtering "
            "(pip install imagehash), or pass --no-dedup to skip it."
        ) from e


def video_id_from_path(path):
    """Derive the video id from the file stem, e.g. '1.mp4' -> '1'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"\d+", stem)
    if m:
        return m.group()
    return re.sub(r"[^A-Za-z0-9_-]", "_", stem) or "x"


def phash_of_frame(frame_bgr, ih, size=64):
    """Perceptual hash of a BGR cv2 frame (cheap: hashed at `size` x `size`)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    pil = Image.fromarray(gray).resize((size, size), Image.BILINEAR)
    return ih.phash(pil)


def hamming(a, b):
    """Hamming distance between two imagehash.ImageHash values."""
    return int(a - b)  # ImageHash.__sub__ counts differing bits


def extract_frames(video_path, video_id, output_dir, every_n, min_laplacian,
                   phash_threshold, use_dedup, recent_window, dry_run):
    """Extract frames from one video. Returns the list of saved file names."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [warn] cannot open {video_path}")
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    saved = skipped_blur = skipped_dup = 0
    last_phash = None
    recent = []  # rolling window of accepted phashes (cross-video dedup)

    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if count % every_n != 0:
            count += 1
            continue
        count += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F).var()
        if lap < min_laplacian:
            skipped_blur += 1
            continue

        if use_dedup:
            ih = _load_imagehash()
            h = phash_of_frame(frame, ih)
            if last_phash is not None and hamming(h, last_phash) < phash_threshold:
                skipped_dup += 1
                continue
            if recent and min(hamming(h, o) for o in recent) < phash_threshold:
                skipped_dup += 1
                continue
            last_phash = h
            recent.append(h)
            if len(recent) > recent_window:
                recent = recent[-recent_window:]

        name = f"v{video_id}_frame_{saved:05d}.jpg"
        out_path = os.path.join(output_dir, name)
        if not dry_run:
            cv2.imwrite(out_path, frame)
        saved += 1

    cap.release()
    print(f"  v{video_id}: kept {saved}, skipped blurry {skipped_blur}, "
          f"near-duplicate {skipped_dup} (of {total} source frames)")
    return [f"v{video_id}_frame_{i:05d}.jpg" for i in range(saved)]


def discover_videos(pattern):
    """'--videos' is either a comma-separated list or a glob (default *.mp4)."""
    if "," in pattern:
        paths = [p.strip() for p in pattern.split(",") if p.strip()]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"Videos not found: {missing}")
        return paths
    import glob
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No videos match pattern: {pattern}")
    return paths


def write_split(output_dir, split_name, train, val, opts):
    meta = {
        "split": split_name,
        "val_fraction": opts.val_fraction,
        "seed": opts.seed,
        "n_train": len(train),
        "n_val": len(val),
    }
    if opts.dry_run:
        print(f"  [dry-run] would write train.txt ({len(train)}) / val.txt ({len(val)})")
        for line in val[:10]:
            print(f"    val: {line}")
        return
    with open(os.path.join(output_dir, "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train) + ("\n" if train else ""))
    with open(os.path.join(output_dir, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(val) + ("\n" if val else ""))
    with open(os.path.join(output_dir, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  train.txt: {len(train)} | val.txt: {len(val)} | splits.json written")


def build_split(files, split_mode, val_fraction, seed):
    """files = list of (file_name, video_id). Returns (split_name, train, val)."""
    rng = random.Random(seed)
    if split_mode == "video":
        by_video = {}
        for name, vid in files:
            by_video.setdefault(vid, []).append(name)
        videos = sorted(by_video)
        rng.shuffle(videos)
        n_val = max(0, int(round(len(videos) * val_fraction)))
        if n_val == 0 and val_fraction > 0 and len(videos) >= 2:
            n_val = 1
        val_videos = set(videos[:n_val])
        train = [n for vid in videos for n in by_video[vid] if vid not in val_videos]
        val = [n for vid in videos for n in by_video[vid] if vid in val_videos]
        return "video", train, val
    names = [n for n, _ in files]
    rng.shuffle(names)
    n_val = max(0, int(round(len(names) * val_fraction)))
    if n_val == 0 and val_fraction > 0 and len(names) >= 2:
        n_val = 1
    return "random", names[n_val:], names[:n_val]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--videos", default="*.mp4",
                   help="comma-separated list or glob of video files (default: *.mp4)")
    p.add_argument("--output-dir", default="./data/frames")
    p.add_argument("--every-n", type=int, default=30, help="keep every Nth source frame")
    p.add_argument("--min-laplacian", type=float, default=80,
                   help="drop frames whose Laplacian variance is below this (blur)")
    p.add_argument("--phash-threshold", type=int, default=5,
                   help="drop frames whose phash hamming distance to a kept frame is below this")
    p.add_argument("--no-dedup", action="store_true", help="disable near-duplicate filtering")
    p.add_argument("--recent-window", type=int, default=32,
                   help="how many recent accepted phashes are compared against")
    p.add_argument("--split", choices=["none", "video", "random"], default="none",
                   help="write train.txt / val.txt lists; 'video' keeps whole videos in one split")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="scan and report, write nothing")
    opts = p.parse_args()

    os.makedirs(opts.output_dir, exist_ok=True)
    videos = discover_videos(opts.videos)
    print(f"{len(videos)} video(s) -> {opts.output_dir}")

    files = []  # (file_name, video_id)
    for path in videos:
        vid = video_id_from_path(path)
        names = extract_frames(path, vid, opts.output_dir, opts.every_n,
                               opts.min_laplacian, opts.phash_threshold,
                               not opts.no_dedup, opts.recent_window, opts.dry_run)
        files.extend((n, vid) for n in names)

    if not files:
        raise SystemExit("No frames survived extraction - check --videos, --min-laplacian, "
                         "--phash-threshold and whether the videos contain motion.")

    print(f"\nTotal kept frames: {len(files)}")
    if opts.split != "none":
        split_name, train, val = build_split(files, opts.split, opts.val_fraction,
                                             opts.seed)
        write_split(opts.output_dir, split_name, train, val, opts)
    else:
        print("No split written (--split none); point the trainer at the output dir directly.")


if __name__ == "__main__":
    main()
