#!/usr/bin/env python
"""merge_eval.py - merge metrics from parallel evaluate_runs.py result files
into the canonical results_template.json.

After running evaluate_runs.py in parallel with disjoint --only sets (e.g.
--results results_eval_gpu0.json --only A,B,C and --results
results_eval_gpu1.json --only D,E), merge each file's runs[*].metrics (and
_controlled_timing if present) into the canonical template.

Usage
-----
  python merge_eval.py --base results_template.json --merge results_eval_gpu0.json,results_eval_gpu1.json
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", default="results_template.json")
    p.add_argument("--merge", required=True,
                   help="comma-separated eval result files to merge in")
    opts = p.parse_args()

    with open(opts.base, "r", encoding="utf-8") as f:
        base = json.load(f)

    merged_any = False
    for path in opts.merge.split(","):
        path = path.strip()
        if not path:
            continue
        with open(path, "r", encoding="utf-8") as f:
            src = json.load(f)
        for run in src["runs"]:
            if src["runs"][run].get("metrics", {}).get("by_scale"):
                base["runs"][run]["metrics"] = src["runs"][run]["metrics"]
                merged_any = True
                print(f"merged {run} metrics from {path}")
        if src.get("_controlled_timing"):
            base["_controlled_timing"] = src["_controlled_timing"]
            print(f"merged _controlled_timing from {path}")

    if not merged_any:
        print("WARNING: no metrics merged - check the --merge files")
    with open(opts.base, "w", encoding="utf-8") as f:
        json.dump(base, f, indent=2)
    print(f"wrote {opts.base}")


if __name__ == "__main__":
    main()
