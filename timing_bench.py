#!/usr/bin/env python
"""timing_bench.py - controlled same-GPU training-cost measurement for Table 7.

Runs ~120 optimizer steps of paper configs D (LoRA+Canny) and E (DoRA+Canny)
SEQUENTIALLY on one GPU, parses the logged seconds/step samples (log_every=5,
so each sample covers 5 optimizer steps), discards the first --discard samples
(default 4 samples = the first ~20 optimizer steps of warmup / JIT / clock
ramp), and reports mean +/- sd per config. Records GPU model, driver and torch
version.

This de-confounds the GPU difference between the main runs (D on a 4070 SUPER,
E on a 5060 Ti): the controlled cost figure is same-GPU, and the main-run
seconds/step are NOT cost-comparable across cards (Table 7 carries a GPU column).

Usage
-----
  python timing_bench.py --gpu 1 --results results_template.json
  python timing_bench.py --gpu 1 --steps 120 --discard 4
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


def base_args(cfg_id, steps):
    common = ["--condition", "canny", "--max_train_steps_cli", str(steps),
              "--epochs_cli", "300", "--checkpointing_steps", "0",
              "--validation_steps", "0", "--log_every", "5",
              "--lr_warmup_steps", "100", "--seed", "42"]
    if cfg_id == "E":
        return ["--use_dora"] + common
    return common


def gpu_info(gpu):
    out = {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
             "--id", str(gpu)],
            capture_output=True, text=True, timeout=30)
        out["gpu_smi"] = r.stdout.strip()
    except Exception as e:
        out["gpu_smi"] = f"n/a ({e})"
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception:
        out["torch"] = "n/a"
    return out


def run_one(cfg_id, gpu, steps):
    out_dir = os.path.join(ROOT, "runs", f"_timing_{cfg_id}")
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PATHS__OUTPUT_DIR": out_dir,
        "RUN_LOG_FALLBACK": os.path.join(out_dir, "runs_log.jsonl"),
        "TRAIN__PATIENCE": "999",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MONGO_DISABLE": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    t0 = time.time()
    proc = subprocess.run([sys.executable, os.path.join(ROOT, "train_image_gen.py")]
                          + base_args(cfg_id, steps),
                          cwd=ROOT, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"[{cfg_id}] trainer failed rc={proc.returncode}: {proc.stderr[-600:]}")
        return None
    samples = [float(m) for m in
               re.findall(r"s_step=(\d+\.\d+)", proc.stderr + proc.stdout)]
    log = os.path.join(out_dir, "runs_log.jsonl")
    final = None
    if os.path.isfile(log):
        lines = [l for l in open(log, encoding="utf-8") if l.strip()]
        if lines:
            final = json.loads(lines[-1]).get("metrics", {})
    return {"config": cfg_id, "wall_min": dt / 60,
            "samples": samples, "final": final}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--discard", type=int, default=4,
                   help="first N logged s_step samples to drop as warmup "
                        "(each sample = log_every=5 optimizer steps, so the "
                        "default 4 samples = ~20 warmup steps)")
    p.add_argument("--results", default="results_template.json")
    p.add_argument("--runs", default="D,E")
    opts = p.parse_args()

    print("GPU/driver/torch:", gpu_info(opts.gpu))
    summary = {}
    for cfg in [r.strip() for r in opts.runs.split(",") if r.strip()]:
        print(f"timing config {cfg} on gpu {opts.gpu} ({opts.steps} steps)...")
        r = run_one(cfg, opts.gpu, opts.steps)
        if r is None:
            continue
        kept = r["samples"][opts.discard:]
        if kept:
            mean = sum(kept) / len(kept)
            sd = (sum((x - mean) ** 2 for x in kept) / (len(kept) - 1)) ** 0.5
            r["seconds_per_step_mean"], r["seconds_per_step_sd"] = mean, sd
            r["seconds_per_step_samples"] = kept
            r["peak_gpu_mem_gb"] = (r["final"] or {}).get("peak_gpu_mem_gb")
        summary[cfg] = {k: r.get(k) for k in
                        ("wall_min", "seconds_per_step_mean", "seconds_per_step_sd",
                         "peak_gpu_mem_gb", "seconds_per_step_samples")}
        print(f"  {cfg}: {json.dumps(summary[cfg], indent=2)}")

    if opts.results and os.path.isfile(opts.results):
        with open(opts.results, "r", encoding="utf-8") as f:
            results = json.load(f)
        timing = results.setdefault("_controlled_timing", {})
        timing["gpu"] = "RTX 5060 Ti" if opts.gpu == 1 else "RTX 4070 SUPER"
        timing["steps"] = opts.steps
        timing["discard_first_samples"] = opts.discard
        timing["status"] = "COMPUTED"
        for cfg, r in summary.items():
            if cfg in results["runs"]:
                results["runs"][cfg]["training"]["seconds_per_step"] = \
                    r.get("seconds_per_step_mean")
                results["runs"][cfg]["training"]["seconds_per_step_sd"] = \
                    r.get("seconds_per_step_sd")
                results["runs"][cfg]["training"]["peak_gpu_mem_gb"] = \
                    r.get("peak_gpu_mem_gb")
            timing[f"{cfg}_seconds_per_step"] = r.get("seconds_per_step_mean")
            timing[f"{cfg}_seconds_per_step_sd"] = r.get("seconds_per_step_sd")
        timing["gpu_info"] = gpu_info(opts.gpu)
        with open(opts.results, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"updated {opts.results} timing fields")


if __name__ == "__main__":
    main()
