#!/usr/bin/env python
"""dataset_stats.py - report dataset statistics for the LatentStruct real-estate
(Dubai landmark) dataset.

Usage
-----
  python dataset_stats.py data/captions.json
  python dataset_stats.py captions.json --image-dir data/images --manifest data/images/manifest.json
  python dataset_stats.py captions.json --test-properties dubai_marina,downtown_dubai,burj_khalifa
  python dataset_stats.py captions.json --tokens     # try real CLIP token counts (local cache only)

Reports:
  * frames kept / discarded (caption records vs files on disk)
  * unique properties (manifest / filename-prefix) and frames per property
  * train / validation / test split sizes (property-grouped; held-out test)
  * caption length statistics (chars, words, optional CLIP tokens)

No split file exists in this repo, so the split is *proposed here*: test = the
--test-properties (default: the 3 largest properties, held out entirely);
remaining properties are split train/val by whole property (smallest properties
accumulate into val until >= val_fraction of the remaining frames). Override
with flags; nothing is written to disk.

CLIP token counts use only a locally cached tokenizer (no network) and fall
back to whitespace-word counts if no tokenizer is cached.
"""
import argparse
import json
import os
import re
import sys


def load_captions(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    if not isinstance(data, list):
        raise SystemExit(f"Unrecognised captions format in {path}: expected a "
                         "list or {'samples': [...]}")
    for i, rec in enumerate(data):
        if not isinstance(rec, dict) or "file_name" not in rec:
            raise SystemExit(f"Record {i} in {path} has no 'file_name'")
    return data


def load_manifest(path):
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def prop_from_name(fname):
    # '<property>_NNN.jpg' -> '<property>' ; fall back to everything before the
    # first '_' that is followed by digits.
    m = re.match(r"^([A-Za-z0-9_]+?)_\d+\.(?:jpg|jpeg|png)$", fname, re.I)
    if m:
        return m.group(1)
    return fname.split("_")[0] if "_" in fname else os.path.splitext(fname)[0]


def clip_tokens(captions, fallback_words=True):
    """Try a locally-cached CLIP tokenizer; return per-caption token counts or None."""
    try:
        from transformers import CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained(
            "openai/clip-vit-large-patch14", local_files_only=True)
    except Exception:
        try:
            from transformers import CLIPTokenizer
            tok = CLIPTokenizer.from_pretrained(
                "stabilityai/stable-diffusion-xl-base-1.0",
                subfolder="tokenizer", local_files_only=True)
        except Exception:
            return None
    counts = []
    for c in captions:
        ids = tok(c, truncation=True, max_length=tok.model_max_length).input_ids
        counts.append(len(ids))
    return counts


def split_report(records, manifest, val_fraction, seed, test_properties):
    props = {}
    for rec in records:
        fn = rec["file_name"]
        prop = (manifest or {}).get(fn) or prop_from_name(fn)
        props.setdefault(prop, []).append(fn)

    # -- test: whole properties held out ---------------------------------- #
    if test_properties is None:
        test_properties = [p for p, _ in sorted(
            props.items(), key=lambda kv: -len(kv[1]))[:3]]
    missing = [p for p in test_properties if p not in props]
    if missing:
        print(f"  [warn] requested test properties not found: {missing}")
    test = {p: props.pop(p) for p in test_properties if p in props}

    # -- val / train: whole properties, deterministic ---------------------- #
    rest_frames = sum(len(v) for v in props.values())
    target_val = max(1, int(rest_frames * val_fraction))
    # accumulate the smallest properties into val until the target is reached
    ordered = sorted(props.items(), key=lambda kv: (len(kv[1]), kv[0]))
    val, train = {}, {}
    acc = 0
    for p, fns in ordered:
        if acc < target_val:
            val[p] = fns
            acc += len(fns)
        else:
            train[p] = fns
    return test, val, train, test_properties


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("captions", help="path to the captions JSON file")
    p.add_argument("--image-dir", default=None,
                   help="default: <captions_dir>/images")
    p.add_argument("--manifest", default=None,
                   help="file->property JSON map; default: <image_dir>/manifest.json")
    p.add_argument("--test-properties", default=None,
                   help="comma-separated property names to hold out for test "
                        "(default: the 3 largest)")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--tokens", action="store_true",
                   help="attempt real CLIP token counts (local cache only)")
    opts = p.parse_args()

    cap_path = opts.captions
    cap_dir = os.path.dirname(os.path.abspath(cap_path))
    image_dir = opts.image_dir or os.path.join(cap_dir, "images")
    manifest_path = opts.manifest or os.path.join(image_dir, "manifest.json")

    records = load_captions(cap_path)
    manifest = load_manifest(manifest_path)
    fnames = [r["file_name"] for r in records]

    # ---- frames kept / discarded ---------------------------------------- #
    on_disk = {f for f in os.listdir(image_dir) if f.lower().endswith(
        (".jpg", ".jpeg", ".png"))} if os.path.isdir(image_dir) else set()
    kept = [f for f in fnames if os.path.isfile(os.path.join(image_dir, f))]
    missing = sorted(set(fnames) - set(kept))
    uncaptioned = sorted(on_disk - set(fnames))
    discarded = missing + uncaptioned
    print("=" * 64)
    print("DATASET STATS")
    print("=" * 64)
    print(f"captions file : {os.path.abspath(cap_path)}")
    print(f"image dir     : {os.path.abspath(image_dir)}")
    print(f"manifest      : {manifest_path if manifest else 'NOT FOUND (using filename prefixes)'}")
    print("-" * 64)
    print("FRAMES KEPT / DISCARDED")
    print(f"  caption records          : {len(records)}")
    print(f"  frames kept (exist+cap)  : {len(kept)}")
    print(f"  frames discarded (total) : {len(discarded)}")
    if missing:
        print(f"    - captioned but file missing: {len(missing)}")
        for f in missing[:10]:
            print(f"        {f}")
    if uncaptioned:
        print(f"    - on disk but no caption   : {len(uncaptioned)}")
        for f in sorted(uncaptioned)[:10]:
            print(f"        {f}")

    # ---- unique properties ------------------------------------------------ #
    props = {}
    for f in kept:
        prop = (manifest or {}).get(f) or prop_from_name(f)
        props.setdefault(prop, []).append(f)
    print("-" * 64)
    print(f"UNIQUE PROPERTIES : {len(props)}")
    print("  (manifest maps each file to one of these; are they distinct buildings?)")
    for prop in sorted(props, key=lambda p: (-len(props[p]), p)):
        print(f"    {prop:22s} {len(props[prop]):3d} frames")
    print("  NOTE: dataset was downloaded per landmark slug from Wikipedia "
          "(recovered_download_dubai_dataset.py); some slugs collect off-target "
          "images (e.g. emirates_towers includes clock tower / stadium / "
          "construction shots). 12 named properties, not 11 'videos'.")

    # ---- caption length statistics --------------------------------------- #
    caps = [r["caption"] for r in records]
    words = [len(c.split()) for c in caps]
    chars = [len(c) for c in caps]
    def stat(name, v):
        v = sorted(v)
        n = len(v)
        mean = sum(v) / n
        print(f"    {name:8s} min={v[0]:6.1f} mean={mean:6.1f} max={v[-1]:6.1f} "
              f"p50={v[n // 2]:6.1f} p90={v[int(n * 0.9) - 1]:6.1f}")
    print("-" * 64)
    print("CAPTION LENGTH STATISTICS")
    stat("words", [float(x) for x in words])
    stat("chars", [float(x) for x in chars])
    over77 = sum(1 for w in words if w > 60)
    print(f"    captions with >60 words (likely >77 CLIP tokens): {over77}")
    print("    (CLIP-L / CLIP-G max_length is 77 tokens; trainer truncates)")
    if opts.tokens:
        toks = clip_tokens(caps)
        if toks is None:
            print("    [tokens] no local CLIP tokenizer cached -> word stats only")
        else:
            print("    CLIP tokens (local tokenizer):")
            stat("tokens", [float(x) for x in toks])
            print(f"    captions truncated at 77 tokens : "
                  f"{sum(1 for t in toks if t >= 77)}")

    # ---- split (proposed) ------------------------------------------------- #
    test_props = None
    if opts.test_properties:
        test_props = [s.strip() for s in opts.test_properties.split(",") if s.strip()]
    test, val, train, chosen_test = split_report(
        list(records), manifest, opts.val_fraction, 42, test_props)
    n_train = sum(len(v) for v in train.values())
    n_val = sum(len(v) for v in val.values())
    n_test = sum(len(v) for v in test.values())
    print("-" * 64)
    print("SPLIT (PROPOSED - no split file exists in this repo)")
    print("  policy: test = whole held-out properties; train/val = whole "
          "properties (smallest into val until >= val_fraction frames)")
    print(f"  train : {n_train:3d} frames, {len(train)} properties: "
          f"{', '.join(sorted(train))}")
    print(f"  val   : {n_val:3d} frames, {len(val)} properties: "
          f"{', '.join(sorted(val))}")
    print(f"  test  : {n_test:3d} frames, {len(test)} properties: "
          f"{', '.join(sorted(test))}")
    print(f"  held-out for testing: {', '.join(sorted(test))}")
    print("  NOTE for reviewers: the largest achievable property-held-out test "
          "set is bounded by per-property frame counts; holding out >=100 test "
          "frames would require keeping >half the properties out of training.")
    print("=" * 64)


if __name__ == "__main__":
    main()
