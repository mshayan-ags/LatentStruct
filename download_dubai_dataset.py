#!/usr/bin/env python
"""
download_dubai_dataset.py - build a real-estate landmark image dataset.

Downloads images of famous Dubai projects (Burj Khalifa, Burj Al Arab, Palm
Jumeirah, Dubai Marina, Museum of the Future, ...) through the Wikipedia API
(no API key needed), then chains the BLIP2 captioner and the CLIP sanity
report so the output is ready for the trainer:

    images  -> data/dubai_images/<landmark>_NNN.jpg
    captions-> data/dubai_captions.json        (trainer format: list of {file_name, caption})
    report  -> data/weak_captions.txt          (report only)

Usage
-----
  python download_dubai_dataset.py                          # all landmarks, 25 each
  python download_dubai_dataset.py --landmarks burj_khalifa,burj_al_arab
  python download_dubai_dataset.py --per-landmark 40 --image-width 1024
  python download_dubai_dataset.py --skip-caption           # images only

Requires: requests, pillow (plus transformers/torch/tqdm/clip for captioning
and the report - the same dataset helpers the trainer uses).
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import time

import requests
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
UTILS = os.path.join(ROOT, "utils")

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "dubai-landmark-dataset-builder/1.0 (contact: local research script)",
}

# Famous Dubai projects: slug -> search terms (Commons search).
LANDMARKS = {
    "burj_khalifa": [
        "Burj Khalifa", "Burj Khalifa skyline", "Burj Khalifa Dubai night",
    ],
    "burj_al_arab": [
        "Burj Al Arab", "Burj Al Arab Jumeirah hotel", "Burj Al Arab exterior",
    ],
    "palm_jumeirah": [
        "Palm Jumeirah", "Palm Jumeirah aerial", "Palm Jumeirah satellite view",
    ],
    "dubai_marina": [
        "Dubai Marina", "Dubai Marina towers", "Dubai Marina skyline",
    ],
    "dubai_mall": [
        "The Dubai Mall", "Dubai Mall fountain", "Dubai Mall exterior",
    ],
    "museum_of_the_future": [
        "Museum of the Future Dubai", "Museum of the Future Dubai exterior",
    ],
    "dubai_frame": [
        "Dubai Frame", "Dubai Frame Zabeel Park",
    ],
    "atlantis_the_palm": [
        "Atlantis The Palm", "Atlantis Dubai hotel exterior",
    ],
    "downtown_dubai": [
        "Downtown Dubai", "Downtown Dubai skyline", "Downtown Dubai fountain",
    ],
    "ain_dubai": [
        "Ain Dubai", "Dubai Eye ferris wheel",
    ],
    "emirates_towers": [
        "Emirates Towers Dubai", "Emirates Towers",
    ],
    "cayan_tower": [
        "Cayan Tower Dubai", "Infinity Tower Dubai",
    ],
    "princess_tower": [
        "Princess Tower Dubai", "Princess Tower Marina",
    ],
    "jumeirah_beach": [
        "Jumeirah Beach Residence", "Jumeirah Beach Dubai",
    ],
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
MIN_WIDTH = 600          # skip tiny icons / thumbnails
MIN_HEIGHT = 400
MAX_BYTES = 8 * 1024 * 1024  # skip absurdly large originals


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _get(url, timeout=60, tries=4):
    """GET with exponential backoff on 429 / 5xx / network errors."""
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 5 * (2 ** attempt)
                print(f"  [retry] {r.status_code} on {url.split('/')[-1][:60]} "
                      f"- waiting {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except (requests.RequestException, ConnectionError) as e:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise ConnectionError(f"failed after {tries} attempts: {url}")


def wikipedia_search(term, limit=50):
    """Return a list of imageinfo dicts from a Wikipedia File-namespace search."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": term,
        "gsrnamespace": "6",          # File: namespace
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": "1024",         # request a 1024px thumburl
        "format": "json",
    }
    r = _get(API + "?" + "&".join(f"{k}={v}" for k, v in params.items()))
    r.raise_for_status()
    data = r.json()
    pages = data.get("query", {}).get("pages", {}) or {}
    infos = []
    for page in pages.values():
        ii = (page.get("imageinfo") or [{}])[0]
        if not ii.get("url"):
            continue
        infos.append(ii)
    return infos


def info_ok(ii):
    """Accept only real bitmap images that are reasonably large."""
    mime = ii.get("mime", "")
    if mime not in ("image/jpeg", "image/png"):
        return False
    w, h = ii.get("width", 0), ii.get("height", 0)
    if w < MIN_WIDTH or h < MIN_HEIGHT:
        return False
    size = ii.get("size", 0)
    if size > MAX_BYTES:
        return False
    url = ii.get("thumburl") or ii.get("url") or ""
    path = url.split("?", 1)[0]  # Wikipedia appends ?utm_source=... to URLs
    if not path.lower().endswith(IMAGE_EXTS):
        return False
    return True


def download_image(url, dest):
    """Download and re-encode to RGB JPEG. Returns bytes written or 0."""
    r = _get(url, timeout=60)
    data = r.content
    if len(data) > MAX_BYTES:
        return 0
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGB")
    img.save(dest, "JPEG", quality=92)
    return os.path.getsize(dest)


def collect_for_landmark(slug, terms, per_landmark, seen, out_dir, dry_run):
    """Download up to per_landmark unique images for one landmark."""
    got, tried = 0, 0
    for term in terms:
        if got >= per_landmark:
            break
        try:
            infos = wikipedia_search(term, limit=per_landmark * 3)
        except Exception as e:
            print(f"  [warn] search '{term}' failed: {e}")
            continue
        for ii in infos:
            if got >= per_landmark:
                break
            if not info_ok(ii):
                continue
            url = ii.get("thumburl") or ii.get("url")
            # dedupe on the file name + size
            fname = url.split("/")[-1].split("?")[0]
            key = (fname, ii.get("size"))
            if key in seen:
                continue
            seen.add(key)
            dest = os.path.join(out_dir, f"{slug}_{got + 1:03d}.jpg")
            tried += 1
            if dry_run:
                got += 1
                print(f"  [dry-run] would download {url} -> {os.path.basename(dest)}")
                continue
            try:
                n = download_image(url, dest)
                if n == 0:
                    continue
                got += 1
                print(f"  {slug}_{got:03d}.jpg  ({n // 1024} KB)  <- {fname}")
            except Exception as e:
                print(f"  [skip] {fname}: {e}")
            time.sleep(0.3)
    return got, tried


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--landmarks", default="all",
                   help="comma-separated slugs, or 'all'")
    p.add_argument("--per-landmark", type=int, default=25)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "data", "dubai_images"))
    p.add_argument("--captions-out", default=os.path.join(ROOT, "data", "dubai_captions.json"))
    p.add_argument("--skip-caption", action="store_true")
    p.add_argument("--skip-report", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    opts = p.parse_args()

    slugs = LANDMARKS.keys() if opts.landmarks == "all" else \
        [s.strip() for s in opts.landmarks.split(",") if s.strip()]
    missing = [s for s in slugs if s not in LANDMARKS]
    if missing:
        raise SystemExit(f"Unknown landmark slugs: {missing} "
                         f"(available: {', '.join(LANDMARKS)})")

    os.makedirs(opts.out_dir, exist_ok=True)
    seen = set()
    manifest = {}
    total = 0
    for slug in slugs:
        print(f"\n=== {slug} ({opts.per_landmark} target) ===")
        n, tried = collect_for_landmark(slug, LANDMARKS[slug], opts.per_landmark,
                                        seen, opts.out_dir, opts.dry_run)
        print(f"  {slug}: got {n} (tried {tried})")
        total += n
        for i in range(1, n + 1):
            manifest[f"{slug}_{i:03d}.jpg"] = slug

    print(f"\nTotal downloaded: {total} images into {opts.out_dir}")
    if not opts.dry_run:
        with open(os.path.join(opts.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    if opts.dry_run:
        print("[dry-run] stopping before captioning.")
        return

    # ---- BLIP2 captions (trainer format) ---------------------------------- #
    if not opts.skip_caption:
        subprocess.run([
            sys.executable, os.path.join(UTILS, "dataset_generator.py"),
            "--image-dir", opts.out_dir,
            "--out", opts.captions_out,
            "--resume",
        ], cwd=ROOT, check=True)
    else:
        print("Skipping captioning (--skip-caption).")

    # ---- CLIP sanity report (report only) ---------------------------------- #
    if not opts.skip_report and os.path.exists(opts.captions_out):
        subprocess.run([
            sys.executable, os.path.join(UTILS, "sanity_check_dataset.py"),
            "--json", opts.captions_out,
            "--image-dir", opts.out_dir,
        ], cwd=ROOT, check=True)
    else:
        print("Skipping sanity report (--skip-report).")

    print(f"\nDataset ready: {opts.out_dir} + {opts.captions_out}")


if __name__ == "__main__":
    main()
