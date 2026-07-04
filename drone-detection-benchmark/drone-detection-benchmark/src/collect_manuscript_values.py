"""collect_manuscript_values.py — read every results/*.json and print one
consolidated block that maps each manuscript placeholder to its computed value,
plus build Table III / Table IV / Table V rows ready to paste.
"""
import json
import os
from glob import glob

R = "results"


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    models = ["yolov7x", "yolov8x", "yolov11x"]
    metrics = {m: load(f"{R}/metrics_{m}.json") for m in models}
    speed = {m: load(f"{R}/speed_{m}.json") for m in models}
    robust = {m: load(f"{R}/robustness_{m}.json") for m in models}
    sig = load(f"{R}/significance.json")
    stats = load(f"{R}/dataset_stats.json")

    print("=" * 70)
    print("MANUSCRIPT VALUES — paste these into the revised manuscript")
    print("=" * 70)

    if stats and stats.get("val", {}).get("resolution_min"):
        v = stats["val"]
        print("\n[A6] Dataset")
        print(f"  resolution range: {v['resolution_min']} to {v['resolution_max']} px")
        if "size_distribution_pct" in v:
            sd = v["size_distribution_pct"]
            print(f"  size distribution (val): {sd['small']}% small / "
                  f"{sd['medium']}% medium / {sd['large']}% large")

    print("\n[Table III] Detection performance")
    print(f"  {'model':9} {'P':>6} {'R':>6} {'F1':>6} {'mAP50':>7} "
          f"{'mAP5095':>8} {'AUC':>6}")
    for m in models:
        d = metrics[m]
        if d:
            print(f"  {m:9} {d['precision@0.25']:>6} {d['recall@0.25']:>6} "
                  f"{d['F1@0.25']:>6} {d['mAP@0.5']:>7} {d['mAP@0.5:0.95']:>8} "
                  f"{d['AUC_ROC']:>6}")

    print("\n[Figure 2] Confusion matrices (TP / FN / FP / TN)")
    for m in models:
        d = metrics[m]
        if d:
            c = d["confusion"]
            print(f"  {m:9} {c['TP']} / {c['FN']} / {c['FP']} / {c['TN']}")

    print("\n[Table IV] Computational efficiency")
    for m in models:
        s = speed[m]
        if s:
            print(f"  {m:9} params={s['params_M']}M GFLOPs={s['GFLOPs']} "
                  f"lat={s['latency_ms_mean']}ms FPS={s['FPS']} (device {s['device']})")

    print("\n[Table V] Robustness (mean mAP@0.5 over 5 runs)")
    for m in models:
        rb = robust[m]
        if rb:
            row = " ".join(f"{k}={rb[k]['mean']}" for k in rb)
            print(f"  {m:9} {row}")

    if sig:
        pt = sig.get("paired_tests", {}).get("yolov11x_vs_yolov8x")
        bc = sig.get("bootstrap_ci_map50", {}).get("yolov11x_vs_yolov8x")
        print("\n[H5] YOLOv11x vs YOLOv8x significance")
        if pt:
            print(f"  N={pt['n']} delta={pt['delta']} p={pt['paired_t_p']} "
                  f"Cohen_d={pt['cohens_d']}")
        if bc:
            print(f"  bootstrap 95% CI = {bc['ci95']}")

    env = "environment.txt"
    if os.path.exists(env):
        print("\n[A3] Environment / versions")
        print("  " + open(env).read().strip().replace("\n", "\n  "))
    print("\n[A3] seed = 0   (primary run; statistics use seeds 0..4)")
    print("=" * 70)


if __name__ == "__main__":
    main()
