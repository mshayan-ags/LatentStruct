#!/usr/bin/env python
"""evaluate_runs.py - score the manuscript's five configurations (A-E) on the
held-out property test set and fill results_template.json.

Manuscript Table 4 configuration IDs and their input sets:
    A  SDXL base, no ControlNet, no adapter       -> captions only
    B  + Canny ControlNet, no adapter             -> captions + edge maps; sampled
                                                     at s in {0.3, 0.5, 0.7, 1.0}
    C  LoRA, conditioning scale 0                 -> captions only (+ LoRA adapter)
    D  LoRA + Canny ControlNet                    -> captions + edge maps; s sweep
    E  DoRA + Canny ControlNet                    -> captions + edge maps; s sweep

Protocol (Section 5.1 as corrected): with <20 validation samples, the FINAL-STEP
adapter is exported and reported (best-checkpoint selection and early stopping
are disabled); validation loss is a diagnostic only. Default --adapter is
therefore 'final'.

Metrics (paper protocol):
  * FID / KID  - torchvision InceptionV3 pool3 (2048-d) features; FID Frechet
                 distance; KID unbiased polynomial-kernel MMD, 100 random
                 subsets of <=50 images per side. Reported per (config, scale)
                 with real/generated sample counts; KID is the primary
                 distributional metric, FID a sanity check (small real set).
  * CLIPScore  - openai CLIP ViT-B/32 mean cosine over (prompt, image) pairs
  * edge F1    - Canny(generated) vs Canny(conditioning map), Chebyshev 2 px
                 tolerance (dilation), precision/recall/F1
  * SSIM       - Gaussian 11/1.5 over RGB channels
  * per-property + bootstrap - per-property means per scale (sign-consistency
                 is the primary inference rule); 1000 property resamples give
                 a secondary 95% CI

Usage
-----
  python evaluate_runs.py --runs-dir runs --results results_template.json
  python evaluate_runs.py --runs-dir runs --adapter final_ema --num-samples 8
  python evaluate_runs.py --runs-dir runs --only B,D,E --skip-fidkid
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

# Keep model-weight downloads inside the workspace (sandbox-friendly).
_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_HOME", os.path.join(_ROOT, ".torch_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_CLIP_CACHE = os.path.join(_ROOT, ".clip_cache")
_DEPTH_MODEL_DIR = os.path.join(_ROOT, ".depth_model")

SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET = {"canny": "diffusers/controlnet-canny-sdxl-1.0"}
NEGATIVE = "blurry, low quality, watermark, text artifacts"
RES = 512
SWEEP_SCALES = [0.3, 0.5, 0.7, 1.0]

PAPER_CONFIGS = {
    "A": {"adapter": None, "controlnet": None, "scales": [None],
          "desc": "SDXL base (captions only)"},
    "B": {"adapter": None, "controlnet": "canny", "scales": SWEEP_SCALES,
          "desc": "Canny ControlNet only"},
    "C": {"adapter": "peft", "controlnet": None, "scales": [None],
          "desc": "LoRA s=0 (captions only)"},
    "D": {"adapter": "peft", "controlnet": "canny", "scales": SWEEP_SCALES,
          "desc": "LoRA + Canny"},
    "E": {"adapter": "peft", "controlnet": "canny", "scales": SWEEP_SCALES,
          "desc": "DoRA + Canny"},
}


def scale_key(s):
    return "none" if s is None else f"s{s:g}"


# --------------------------------------------------------------------------- #
# image preprocessing (matches trainer: crop mode, Canny 100/200, 512px)
# --------------------------------------------------------------------------- #
def fit_image(img, res=RES):
    w, h = img.size
    s = res / min(w, h)
    nw, nh = max(res, round(w * s)), max(res, round(h * s))
    img = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - res) // 2, (nh - res) // 2
    return img.crop((left, top, left + res, top + res))


def canny_map(img):
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 100, 200)


def control_image(img):
    return Image.fromarray(canny_map(fit_image(img))).convert("RGB")


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def ssim_np(a, b, win=11, sigma=1.5, k1=0.01, k2=0.03):
    """SSIM (Gaussian 11/1.5) over RGB, mean of channels. a, b: uint8 arrays."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    c1, c2 = (k1 * 255) ** 2, (k2 * 255) ** 2
    c = (win - 1) / 2.0
    g = np.exp(-(((np.arange(win)[:, None] - c) ** 2 +
                  (np.arange(win)[None, :] - c) ** 2) / (2 * sigma * sigma))).astype(np.float32)
    g /= g.sum()
    win_ = g[:, :, None]
    def filt(x):
        return np.stack([cv2.filter2D(x[:, :, ch], -1, win_) for ch in range(3)], axis=-1)
    ma, mb = filt(a), filt(b)
    va, vb = filt(a * a) - ma * ma, filt(b * b) - mb * mb
    cab = filt(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / \
        ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s.mean())


def edge_f1(gen, cond, tol=2):
    """Edge precision/recall/F1 with Chebyshev `tol`-px matching (dilation).

    tp = generated edge pixels within tol of a reference edge
    fp = generated edge pixels not within tol of any reference edge
    fn = reference edge pixels not within tol of any generated edge
    A uniform 1-px shift of a thin line therefore gives P = R = F1 = 1.0."""
    e = (canny_map(gen) > 0).astype(np.uint8)
    c = (np.asarray(cond) > 0).astype(np.uint8) if not isinstance(cond, np.ndarray) \
        else (cond > 0).astype(np.uint8)
    if tol > 0:
        k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
        c_d = cv2.dilate(c, k, iterations=1)
        e_d = cv2.dilate(e, k, iterations=1)
    else:
        c_d, e_d = c, e
    tp = int(np.logical_and(e, c_d).sum())
    fp = int(np.logical_and(e, 1 - c_d).sum())
    fn = int(np.logical_and(c, 1 - e_d).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


class FidKid:
    """FID + KID over torchvision InceptionV3 pool3 (2048-d) features."""

    def __init__(self, device):
        import torchvision
        from torchvision.models import Inception_V3_Weights, inception_v3
        from torchvision.models.feature_extraction import create_feature_extractor
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1,
                             transform_input=True).to(device).eval()
        for p in model.parameters():
            p.requires_grad = False
        self.model = create_feature_extractor(model, return_nodes={"avgpool": "pool3"})
        self.pre = Inception_V3_Weights.IMAGENET1K_V1.transforms()
        self.device = device
        self.real_feats, self.fake_feats = [], []

    @torch.no_grad()
    def _feats(self, images):
        xs = torch.stack([self.pre(i.convert("RGB")) for i in images]).to(self.device)
        return self.model(xs)["pool3"].flatten(1).float().cpu().numpy()

    def add_real(self, images):
        self.real_feats.append(self._feats(images))

    def add_fake(self, images):
        self.fake_feats.append(self._feats(images))

    def compute(self):
        r = np.concatenate(self.real_feats, axis=0)
        f = np.concatenate(self.fake_feats, axis=0)
        return float(fid_np(r, f)), float(kid_np(r, f)), len(r), len(f)


def fid_np(r, f):
    from scipy.linalg import sqrtm
    mu1, mu2 = r.mean(axis=0), f.mean(axis=0)
    s1, s2 = np.cov(r, rowvar=False), np.cov(f, rowvar=False)
    ss = sqrtm(s1 @ s2)
    if np.iscomplexobj(ss):
        ss = ss.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2.0 * ss))


def kid_np(r, f, degree=3, coef0=1.0, subsets=100, subset_size=50, seed=0):
    """Unbiased polynomial-kernel MMD over raw inception features, averaged
    over `subsets` random subsets of <= `subset_size` images (100 x <=50)."""
    gamma = 1.0 / r.shape[1]
    k = max(2, min(len(r), len(f), subset_size))

    def mmd(x, y):
        n, m = len(x), len(y)
        kxx = (gamma * x @ x.T + coef0) ** degree
        kyy = (gamma * y @ y.T + coef0) ** degree
        kxy = (gamma * x @ y.T + coef0) ** degree
        xx = (kxx.sum() - np.trace(kxx)) / (n * (n - 1)) if n > 1 else 0.0
        yy = (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) if m > 1 else 0.0
        return xx + yy - 2.0 * kxy.mean()

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(subsets):
        ix = rng.choice(len(r), size=k, replace=False)
        iy = rng.choice(len(f), size=k, replace=False)
        vals.append(mmd(r[ix], f[iy]))
    return float(np.mean(vals))


def clip_score_images(clip_model, clip_pre, images, texts, device):
    import clip
    with torch.no_grad():
        fi = clip_model.encode_image(torch.stack([clip_pre(i) for i in images]).to(device))
        ft = clip_model.encode_text(clip.tokenize(texts, truncate=True).to(device))
        fi, ft = fi / fi.norm(dim=-1, keepdim=True), ft / ft.norm(dim=-1, keepdim=True)
    return float((fi * ft).sum(dim=-1).mean())


def load_clip(device):
    import clip
    if not hasattr(load_clip, "model"):
        os.makedirs(_CLIP_CACHE, exist_ok=True)
        load_clip.model, load_clip.pre = clip.load(
            "ViT-B/32", device=device, download_root=_CLIP_CACHE)
    return load_clip.model, load_clip.pre


def property_bootstrap(props, n_iter, seed):
    rng = np.random.default_rng(seed)
    names = list(props)
    means = []
    for _ in range(n_iter):
        pick = [rng.choice(names) for _ in names]
        vals = [v for p in pick for v in props[p]]
        means.append(float(np.mean(vals)))
    return float(np.mean(means)), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


# --------------------------------------------------------------------------- #
# pipelines + generation
# --------------------------------------------------------------------------- #
def build_pipe(conf, adapter_dir, device):
    from diffusers import (ControlNetModel, EulerDiscreteScheduler,
                           StableDiffusionXLControlNetPipeline,
                           StableDiffusionXLPipeline)
    from peft import PeftModel
    if conf["controlnet"] is None:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            SDXL, torch_dtype=torch.bfloat16, variant="fp16",
            use_safetensors=True).to(device)
    else:
        controlnet = ControlNetModel.from_pretrained(
            CONTROLNET[conf["controlnet"]], torch_dtype=torch.bfloat16).to(device)
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            SDXL, controlnet=controlnet, torch_dtype=torch.bfloat16,
            variant="fp16", use_safetensors=True).to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    if conf["adapter"] is not None and adapter_dir and os.path.isdir(adapter_dir):
        pipe.unet = PeftModel.from_pretrained(pipe.unet, adapter_dir)
        pipe.unet.eval()
    elif conf["adapter"] is not None:
        raise SystemExit(f"adapter dir missing for config: {adapter_dir}")
    return pipe


def generate(pipe, prompt, control, cn_scale, opts, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    kw = dict(prompt=prompt, negative_prompt=NEGATIVE,
              height=opts.resolution, width=opts.resolution,
              num_inference_steps=opts.steps, guidance_scale=opts.cfg, generator=g)
    if control is not None:
        kw["image"] = control
        kw["controlnet_conditioning_scale"] = cn_scale
    return pipe(**kw).images[0].convert("RGB")


# --------------------------------------------------------------------------- #
# data helpers
# --------------------------------------------------------------------------- #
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
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--results", default="results_template.json")
    p.add_argument("--adapter", default="final",
                   help="final / final_ema / best / best_ema (protocol: final)")
    p.add_argument("--captions", default="data/captions.json")
    p.add_argument("--image-dir", default="data/images")
    p.add_argument("--manifest", default="data/images/manifest.json")
    p.add_argument("--test-properties", default="ain_dubai,downtown_dubai,dubai_marina")
    p.add_argument("--only", default="A,B,C,D,E", help="comma list of config IDs")
    p.add_argument("--scales", default=None,
                   help="override sweep scales, e.g. '0.3,0.5,0.7,1.0'")
    p.add_argument("--num-samples", type=int, default=4, help="generations per (test image, scale)")
    p.add_argument("--steps", type=int, default=25,
                   help="sampler steps (paper: Euler, 25 steps, CFG 5.0)")
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap-n", type=int, default=1000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip-fidkid", action="store_true")
    p.add_argument("--no-save-images", action="store_true")
    opts = p.parse_args()

    only = [r.strip() for r in opts.only.split(",") if r.strip()]
    test_props = [s.strip() for s in opts.test_properties.split(",") if s.strip()]

    captions = load_captions(opts.captions)
    manifest = None
    if os.path.isfile(opts.manifest):
        with open(opts.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    test = [r for r in captions if prop_of(r["file_name"], manifest) in test_props]
    if not test:
        raise SystemExit(f"no test images for properties {test_props}")
    real_imgs = [fit_image(Image.open(os.path.join(opts.image_dir, r["file_name"])).convert("RGB"))
                 for r in test]
    print(f"test set: {len(test)} images, properties {test_props}")

    with open(opts.results, "r", encoding="utf-8") as f:
        results = json.load(f)

    device = torch.device(opts.device)
    scored_any = False
    for run in only:
        if run not in results["runs"]:
            continue
        conf = PAPER_CONFIGS[run]
        adapter_dir = os.path.join(opts.runs_dir, run, opts.adapter) \
            if conf["adapter"] is not None else None
        if conf["adapter"] is not None and not os.path.isdir(adapter_dir):
            print(f"[skip] {run}: no {adapter_dir}")
            continue
        scales = conf["scales"]
        if opts.scales is not None:
            scales = [float(x) for x in opts.scales.split(",") if x.strip()]
        print(f"=== {run} [{conf['desc']}] scales={[scale_key(s) for s in scales]} ===")
        pipe = build_pipe(conf, adapter_dir, device)

        # ---- generate per scale ------------------------------------------ #
        gen_by_scale = {scale_key(s): [] for s in scales}
        gen_dir = os.path.join(opts.runs_dir, run, "eval", "generated")
        os.makedirs(gen_dir, exist_ok=True)
        per_scale_items = {scale_key(s): {pr: [] for pr in test_props} for s in scales}
        for i, (rec, real) in enumerate(zip(test, real_imgs)):
            control = control_image(real) if conf["controlnet"] is not None else None
            for s in scales:
                for k in range(opts.num_samples):
                    seed = opts.seed + i * 1000 + int(s * 100 if s is not None else 0) * 10 + k
                    out = generate(pipe, rec["caption"], control, s, opts, device, seed)
                    if not opts.no_save_images:
                        fn = os.path.join(gen_dir, f"{rec['file_name'][:-4]}_s{scale_key(s)}_n{k}.png")
                        out.save(fn)
                    gen_by_scale[scale_key(s)].append(out)
                    per_scale_items[scale_key(s)][prop_of(rec["file_name"], manifest)].append(
                        {"image": out, "real": real, "cond": control,
                         "caption": rec["caption"]})

        clip_model, clip_pre = load_clip(device)
        metrics = {"by_scale": {}, "bootstrap": {"n_test_properties": len(test_props), "by_scale": {}}}
        for sk, items in per_scale_items.items():
            f1_vals, ssim_vals, clip_vals, prop_of_img = [], [], [], []
            for pr, arr in items.items():
                for it in arr:
                    ssim_vals.append(ssim_np(np.array(it["image"]), np.array(it["real"])))
                    clip_vals.append(clip_score_images(clip_model, clip_pre,
                                                       [it["image"]], [it["caption"]], device))
                    prop_of_img.append(pr)
                    f1_vals.append(edge_f1(it["image"], it["cond"]) if it["cond"] is not None else None)

            # FID/KID for this scale (fresh FidKid so fakes don't accumulate)
            if not opts.skip_fidkid:
                fk = FidKid(device)
                fk.add_real(real_imgs)
                fk.add_fake([it["image"] for pr in items.values() for it in pr])
                fid, kid, n_real, n_gen = fk.compute()
                fk = None
                torch.cuda.empty_cache()
            else:
                fid, kid, n_real, n_gen = None, None, len(real_imgs), \
                    sum(len(a) for a in items.values())

            per_prop = {}
            boot_props = {pr: {"clipscore": [], "edge_f1": [], "ssim": []} for pr in items}
            for v, pr in zip(clip_vals, prop_of_img):
                boot_props[pr]["clipscore"].append(v)
            for v, pr in zip(ssim_vals, prop_of_img):
                boot_props[pr]["ssim"].append(v)
            for v, pr in zip(f1_vals, prop_of_img):
                if v is not None:
                    boot_props[pr]["edge_f1"].append(v)
            for pr in boot_props:
                per_prop[pr] = {"n": len(boot_props[pr]["clipscore"])}
                for m in ("clipscore", "edge_f1", "ssim"):
                    vals = boot_props[pr][m]
                    per_prop[pr][m] = float(np.mean(vals)) if vals else None
            boot = {}
            for m in ("clipscore", "edge_f1", "ssim"):
                d = {pr: boot_props[pr][m] for pr in boot_props if boot_props[pr][m]}
                boot[m] = property_bootstrap(d, opts.bootstrap_n, opts.seed) if d else (None, None, None)

            metrics["by_scale"][sk] = {
                "kid": kid, "fid": fid,
                "clipscore": float(np.mean(clip_vals)),
                "edge_f1": float(np.mean([v for v in f1_vals if v is not None]))
                           if any(v is not None for v in f1_vals) else None,
                "ssim": float(np.mean(ssim_vals)),
                "n_real": n_real, "n_generated": n_gen,
                "per_property": per_prop,
            }
            metrics["bootstrap"]["by_scale"][sk] = {
                "clipscore_mean": boot["clipscore"][0], "clipscore_ci95": boot["clipscore"][1:],
                "edge_f1_mean": boot["edge_f1"][0], "edge_f1_ci95": boot["edge_f1"][1:],
                "ssim_mean": boot["ssim"][0], "ssim_ci95": boot["ssim"][1:],
            }
            row = metrics["by_scale"][sk]
            print(f"  {run}@{sk}: fid {row['fid']} kid {row['kid']} clip {row['clipscore']:.4f} "
                  f"edge_f1 {row['edge_f1']} ssim {row['ssim']:.4f} (n={row['n_real']}/{row['n_generated']})")

        m = results["runs"][run]["metrics"]
        m["by_scale"] = metrics["by_scale"]
        m["bootstrap"] = metrics["bootstrap"]
        m["_eval_seed"] = opts.seed
        m["_num_samples_per_image"] = opts.num_samples
        m["_adapter"] = opts.adapter
        scored_any = True
        pipe = None
        torch.cuda.empty_cache()
        # incremental write: results survive a crash and allow parallel --only splits
        with open(opts.results, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[incremental] {run} written to {opts.results}")

    if not scored_any:
        print("\nNo runs scored; results_template.json left unchanged.")
        return 1
    results["_status"]["evaluation"] = f"COMPUTED {time.strftime('%Y-%m-%dT%H:%M:%S%z')}"
    with open(opts.results, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nresults written to {opts.results}")


if __name__ == "__main__":
    sys.exit(main())
