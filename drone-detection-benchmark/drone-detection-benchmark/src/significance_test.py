"""significance_test.py — statistical validation of the model comparison
(Comment H5), computed from the REAL training logs and per-image AP files.

Two analyses:
  (1) Across-seed paired comparison of mAP@0.5 (paired t-test, Wilcoxon, Cohen's d)
      using the best validation mAP from each run's results.csv.
  (2) Per-image bootstrap 95% CI on the mAP@0.5 difference, from the
      per_image_ap_<model>.csv files written by evaluate.py.

Run AFTER training the repeated seeds (0..4) for at least two models and running
evaluate.py for each.

Usage:
    python src/significance_test.py \
        --runs-glob "runs/*_seed*/results.csv" \
        --per-image-dir results
"""
import argparse
import json
import os
import re
from glob import glob

import numpy as np
import pandas as pd
from scipy import stats

MAP_COLS = ["metrics/mAP50(B)", "metrics/mAP_0.5", "metrics/mAP50"]


def model_of(path):
    s = path.lower()
    if "11" in s:
        return "yolov11x"
    if "v8" in s or "8x" in s:
        return "yolov8x"
    if "v7" in s or "7x" in s:
        return "yolov7x"
    return "unknown"


def best_map(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for c in MAP_COLS:
        if c in df.columns:
            return float(df[c].max())
    raise KeyError(f"No mAP@0.5 column in {csv_path}; has {list(df.columns)}")


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    t, p_t = stats.ttest_rel(b, a)
    out = {"delta": round(float(b.mean() - a.mean()), 4),
           "paired_t_p": round(float(p_t), 4),
           "n": int(len(a))}
    if len(a) >= 3:
        try:
            _, p_w = stats.wilcoxon(b, a)
            out["wilcoxon_p"] = round(float(p_w), 4)
        except ValueError:
            out["wilcoxon_p"] = None
    pooled = np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2) + 1e-12
    out["cohens_d"] = round(float((b.mean() - a.mean()) / pooled), 3)
    return out


def bootstrap_ci(ap_a, ap_b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(ap_a))
    diffs = np.empty(n)
    for i in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        diffs[i] = ap_b[s].mean() - ap_a[s].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(ap_b.mean() - ap_a.mean()), 4), round(float(lo), 4), round(float(hi), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-glob", default="runs/*_seed*/results.csv")
    ap.add_argument("--per-image-dir", default="results")
    ap.add_argument("--out", default="results/significance.json")
    args = ap.parse_args()

    # (1) across-seed mAP grouped by model
    by_model = {}
    for csv in sorted(glob(args.runs_glob)):
        m = model_of(csv)
        by_model.setdefault(m, []).append(best_map(csv))
    report = {"across_seed_map50": {k: [round(x, 4) for x in v]
                                    for k, v in by_model.items()}}

    pairs = [("yolov8x", "yolov11x"), ("yolov7x", "yolov11x"), ("yolov7x", "yolov8x")]
    report["paired_tests"] = {}
    for a, b in pairs:
        if a in by_model and b in by_model and len(by_model[a]) == len(by_model[b]) \
                and len(by_model[a]) >= 2:
            report["paired_tests"][f"{b}_vs_{a}"] = paired(by_model[a], by_model[b])

    # (2) per-image bootstrap CI
    report["bootstrap_ci_map50"] = {}
    for a, b in pairs:
        fa = os.path.join(args.per_image_dir, f"per_image_ap_{a}.csv")
        fb = os.path.join(args.per_image_dir, f"per_image_ap_{b}.csv")
        if os.path.exists(fa) and os.path.exists(fb):
            apa = np.loadtxt(fa, delimiter=",", skiprows=1)
            apb = np.loadtxt(fb, delimiter=",", skiprows=1)
            if len(apa) == len(apb):
                d, lo, hi = bootstrap_ci(apa, apb)
                report["bootstrap_ci_map50"][f"{b}_vs_{a}"] = {
                    "diff": d, "ci95": [lo, hi]}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print(json.dumps(report, indent=2))

    pt = report["paired_tests"].get("yolov11x_vs_yolov8x")
    bc = report["bootstrap_ci_map50"].get("yolov11x_vs_yolov8x")
    if pt:
        print("\n--- MANUSCRIPT VALUES (Comment H5: YOLOv11x vs YOLOv8x) ---")
        print(f"N = {pt['n']}, delta = {pt['delta']}, paired t p = {pt['paired_t_p']}, "
              f"Cohen's d = {pt['cohens_d']}")
        if bc:
            print(f"per-image bootstrap 95% CI = [{bc['ci95'][0]}, {bc['ci95'][1]}]")


if __name__ == "__main__":
    main()
