#!/usr/bin/env python
"""finalize.py - run the endgame of the evaluation campaign:

  1. collect_runs.py  - fill training/checkpoint fields into results_template.json
     from runs/<R>/runs_log.jsonl (seconds/step, peak GPU memory, best step)
  2. evaluate_runs.py - score all five configurations A-E on the held-out test
     set (adapter=final per corrected Section 5.1; B/D/E sampled at the four
     conditioning scales) and fill by_scale metrics + per-property + bootstrap
  3. prints a compact summary of the filled results table

GPU required for step 2 (SDXL generation + Inception/CLIP scoring).

Usage
-----
  python finalize.py --runs-dir runs --results results_template.json
  python finalize.py --skip-eval      # collection only
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def validate(results, require_fidkid=True, require_training=True):
    """Fail loudly if any scored cell is missing or a trained run lacks its
    training/checkpoint fields. Returns list of problems (empty = OK)."""
    problems = []
    canny_runs = ("B", "D", "E")
    trained_runs = ("C", "D", "E")
    for run in "ABCDE":
        m = results["runs"][run]["metrics"]
        bs = m.get("by_scale") or {}
        if not bs:
            problems.append(f"{run}: metrics.by_scale is EMPTY - not scored")
            continue
        boot_by_scale = (m.get("bootstrap") or {}).get("by_scale") or {}
        for sk, row in bs.items():
            if sk not in boot_by_scale:
                problems.append(f"{run}@{sk}: missing bootstrap.by_scale entry")
            if not row.get("per_property"):
                problems.append(f"{run}@{sk}: missing per_property stats")
            if row.get("n_real") is None or row.get("n_generated") is None:
                problems.append(f"{run}@{sk}: missing n_real/n_generated")
            for key in ("kid", "fid"):
                if require_fidkid and row.get(key) is None:
                    problems.append(f"{run}@{sk}: {key} is None (fidkid required)")
            for key in ("clipscore", "ssim"):
                if row.get(key) is None:
                    problems.append(f"{run}@{sk}: {key} is None")
            if run in canny_runs and row.get("edge_f1") is None:
                problems.append(f"{run}@{sk}: edge_f1 is None (canny config must have it)")
        if require_training and run in trained_runs:
            t = results["runs"][run]["training"]
            if t.get("total_optimizer_steps") != 750:
                problems.append(f"{run}: training.total_optimizer_steps = "
                                f"{t.get('total_optimizer_steps')} (expected 750)")
            if t.get("seconds_per_step") is None:
                problems.append(f"{run}: training.seconds_per_step is None")
            if t.get("peak_gpu_mem_gb") is None:
                problems.append(f"{run}: training.peak_gpu_mem_gb is None")
            ck = results["runs"][run]["checkpoints"]
            if not ck.get("final"):
                problems.append(f"{run}: checkpoints.final missing (reported artifact)")
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--results", default="results_template.json")
    p.add_argument("--adapter", default="final")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--require-fidkid", action="store_true",
                   help="treat missing FID/KID cells as errors (default: off)")
    opts = p.parse_args()

    # 1. collect
    r = subprocess.run([sys.executable, os.path.join(ROOT, "collect_runs.py"),
                        "--runs-dir", opts.runs_dir, "--results", opts.results],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr[-800:])

    # 2. evaluate
    if not opts.skip_eval:
        r = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate_runs.py"),
                            "--runs-dir", opts.runs_dir, "--results", opts.results,
                            "--adapter", opts.adapter],
                           cwd=ROOT, capture_output=True, text=True)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr[-2000:])

    # 3. validate: fail loudly on missing/pending cells
    with open(opts.results, "r", encoding="utf-8") as f:
        results = json.load(f)
    problems = validate(results, require_fidkid=opts.require_fidkid)
    if problems:
        print("\n================ VALIDATION FAILED ================")
        for pr in problems:
            print("  [FAIL]", pr)
        print("===================================================")
        sys.exit(1)
    print("\nvalidation OK: all cells populated")

    # 4. summary
    print("\n================ SUMMARY ================")
    for run in "ABCDE":
        m = results["runs"][run]["metrics"]["by_scale"]
        tr = results["runs"][run]["training"]
        print(f"{run} [{results['runs'][run]['label']}] steps={tr['total_optimizer_steps']} "
              f"s/step={tr['seconds_per_step']} peak_gb={tr['peak_gpu_mem_gb']} best_step={tr['best_step']}")
        for sk, row in m.items():
            print(f"   {sk}: fid={row['fid']} kid={row['kid']} clip={row['clipscore']:.3f} "
                  f"edge_f1={row['edge_f1']} ssim={row['ssim']:.3f} "
                  f"(n={row['n_real']}/{row['n_generated']})")
    print("=========================================")


if __name__ == "__main__":
    main()
