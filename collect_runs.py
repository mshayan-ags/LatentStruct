#!/usr/bin/env python
"""collect_runs.py - fill training/checkpoint fields into results_template.json
from the per-run artifacts produced by train_image_gen.py.

For each run A..E under --runs-dir (default 'runs'):
  * reads runs/<R>/runs_log.jsonl (final record: loss, steps, seconds_per_step,
    peak_gpu_mem_gb, best_step) - falls back to parsing <R>_log.txt for the
    '[metrics] seconds_per_step ...' line
  * records which checkpoint dirs exist (best, best_ema, final, final_ema)
  * reads runs/<R>/checkpoint-*/state.pt for best_step when the log lacks it

Writes the fields into results_template.json (metrics stay null - evaluate_runs.py
fills those). Pure CPU/stdlib; run it whenever runs complete.

Usage
-----
  python collect_runs.py --runs-dir runs --results results_template.json
"""
import argparse
import glob
import json
import os
import re


def load_jsonl(path):
    recs = []
    if not os.path.isfile(path):
        return recs
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def parse_log_txt(path):
    """Fallback: pull '[metrics] ...' line from a Tee'd console log."""
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    m = re.search(r"\[metrics\]\s+seconds_per_step\s+([\d.]+)\s*\|\s*"
                  r"peak_gpu_mem_gb\s+([\d.]+)\s*\|\s*best_step\s+(\d+)", txt)
    if not m:
        return {}
    return {"seconds_per_step": float(m.group(1)),
            "peak_gpu_mem_gb": float(m.group(2)),
            "best_step": int(m.group(3))}


def best_step_from_state(run_dir):
    """Search checkpoint-*/state.pt for the recorded best_step (the step at
    which best_val improved)."""
    best = None
    for sp in sorted(glob.glob(os.path.join(run_dir, "checkpoint-*", "state.pt")),
                     key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1))):
        try:
            import torch
            state = torch.load(sp, map_location="cpu", weights_only=False)
            if "best_step" in state and state["best_step"]:
                best = int(state["best_step"])
            if "best_val" in state:
                best_val = float(state["best_val"])
        except Exception:
            continue
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--results", default="results_template.json")
    opts = p.parse_args()

    with open(opts.results, "r", encoding="utf-8") as f:
        results = json.load(f)

    changed = []
    for run in ["A", "B", "C", "D", "E"]:
        if run not in results["runs"]:
            continue
        run_dir = os.path.join(opts.runs_dir, run)
        if not os.path.isdir(run_dir):
            continue
        rec = load_jsonl(os.path.join(run_dir, "runs_log.jsonl"))
        rec = rec[-1] if rec else {}
        metrics = rec.get("metrics") or {}
        fallback = parse_log_txt(os.path.join(opts.runs_dir, f"{run}_log.txt"))
        if os.path.isfile(os.path.join(opts.runs_dir, f"runs_{run}_log.txt")):
            fallback = parse_log_txt(os.path.join(opts.runs_dir, f"runs_{run}_log.txt"))

        def num(key, fmt=float):
            v = metrics.get(key)
            if v is None:
                v = fallback.get(key)
            return fmt(v) if v is not None else None

        t = results["runs"][run]["training"]
        t["seconds_per_step"] = num("seconds_per_step")
        t["peak_gpu_mem_gb"] = num("peak_gpu_mem_gb")
        t["best_step"] = num("best_step", int)
        t["best_val_loss"] = num("loss")
        t["total_optimizer_steps"] = num("steps", int)
        if t["best_step"] is None:
            t["best_step"] = best_step_from_state(run_dir)

        ck = results["runs"][run]["checkpoints"]
        for name in ("best", "best_ema", "final", "final_ema"):
            ck[name] = os.path.join(opts.runs_dir, run, name) \
                if os.path.isdir(os.path.join(run_dir, name)) else None
        changed.append((run, t["total_optimizer_steps"], t["best_step"]))
        print(f"run {run}: steps={t['total_optimizer_steps']} best_step={t['best_step']} "
              f"s/step={t['seconds_per_step']} peak_gb={t['peak_gpu_mem_gb']} "
              f"ckpts={[k for k, v in ck.items() if v]}")

    with open(opts.results, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"updated {opts.results} ({len(changed)} runs)")


if __name__ == "__main__":
    main()
