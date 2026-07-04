"""make_figures.py — regenerate Figures 1-3 at publication resolution directly
from the JSON produced by evaluate.py and benchmark_speed.py. Because the figures
are built from the same files as the tables, they cannot disagree with Table III
(this resolves the Consistency Note in the response).

Expects, in --results-dir:
    metrics_yolov7x.json, metrics_yolov8x.json, metrics_yolov11x.json   (evaluate.py)
    speed_yolov7x.json,   speed_yolov8x.json,   speed_yolov11x.json     (benchmark_speed.py)

Outputs figures/Figure{1,2,3}.{pdf,png} (vector + 600 dpi).
"""
import argparse
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({"font.size": 20, "font.family": "DejaVu Sans",
                     "axes.titlesize": 22, "axes.labelsize": 22,
                     "xtick.labelsize": 18, "ytick.labelsize": 18,
                     "legend.fontsize": 17, "lines.linewidth": 3.0,
                     "savefig.bbox": "tight"})
MODELS = ["yolov7x", "yolov8x", "yolov11x"]
LABEL = {"yolov7x": "YOLOv7x", "yolov8x": "YOLOv8x", "yolov11x": "YOLOv11x"}
COLOR = {"yolov7x": "#E8403A", "yolov8x": "#1F77E0", "yolov11x": "#2CA02C"}


def load(results_dir, prefix, model):
    p = os.path.join(results_dir, f"{prefix}_{model}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for ext, dpi in (("pdf", None), ("png", 600)):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=dpi, facecolor="white")
    plt.close(fig)


def figure1(metrics, out_dir):
    fig, ax = plt.subplots(1, 2, figsize=(17, 7))
    for m in MODELS:
        d = metrics[m]
        roc = d["roc"]
        ax[0].plot(roc["fpr"], roc["tpr"], color=COLOR[m],
                   label=f"{LABEL[m]} (AUC = {d['AUC_ROC']:.3f})")
    ax[0].plot([0, 1], [0, 1], "--", color="grey", lw=2, label="Random (AUC = 0.500)")
    ax[0].set_xlabel("False Positive Rate"); ax[0].set_ylabel("True Positive Rate")
    ax[0].set_title("(a) ROC Curves"); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1.02)
    ax[0].legend(loc="lower right"); ax[0].grid(alpha=0.3)
    # bar panel of headline metrics
    keys = ["mAP@0.5", "precision@0.25", "recall@0.25", "F1@0.25"]
    x = np.arange(len(keys)); w = 0.25
    for i, m in enumerate(MODELS):
        ax[1].bar(x + (i - 1) * w, [metrics[m][k] for k in keys], w,
                  color=COLOR[m], label=LABEL[m])
    ax[1].set_xticks(x); ax[1].set_xticklabels(["mAP@0.5", "Precision", "Recall", "F1"])
    ax[1].set_ylim(0, 1.0); ax[1].set_title("(b) Detection metrics")
    ax[1].legend(loc="lower right"); ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); save(fig, "Figure1_ROC_metrics", out_dir)


def figure2(metrics, out_dir):
    fig, ax = plt.subplots(1, 3, figsize=(22, 7.5))
    labels = ["Drone", "Background"]
    for a, m in zip(ax, MODELS):
        c = metrics[m]["confusion"]
        cm = np.array([[c["TP"], c["FN"]], [c["FP"], c["TN"]]])
        a.imshow(cm, cmap="Blues")
        a.set_title(LABEL[m], fontsize=24, fontweight="bold")
        a.set_xticks([0, 1]); a.set_yticks([0, 1])
        a.set_xticklabels(labels); a.set_yticklabels(labels, rotation=90, va="center")
        a.set_xlabel("Predicted"); a.set_ylabel("Actual")
        thr = cm.max() * 0.6
        for i in range(2):
            for j in range(2):
                a.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=30,
                       fontweight="bold", color="white" if cm[i, j] > thr else "black")
    fig.suptitle("Confusion Matrices on the Validation Set", fontsize=24,
                 fontweight="bold", y=1.02)
    fig.tight_layout(); save(fig, "Figure2_ConfusionMatrices", out_dir)


def figure3(metrics, speed, out_dir):
    fig, ax = plt.subplots(figsize=(12, 8))
    for m in MODELS:
        fps = speed[m]["FPS"]; mp = metrics[m]["mAP@0.5"] * 100
        par = speed[m]["params_M"]
        ax.scatter(fps, mp, s=par * 22, color=COLOR[m], edgecolor="black",
                   linewidth=2, zorder=4)
        ax.annotate(f"{LABEL[m]}\n{mp:.1f}% | {fps} FPS\n{par}M",
                    (fps, mp), textcoords="offset points", xytext=(0, 36),
                    ha="center", fontsize=15,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white",
                              ec=COLOR[m], lw=2))
    ax.set_xlabel("Inference Speed (FPS)"); ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title("Detection Accuracy vs. Inference Speed Trade-off")
    ax.grid(alpha=0.3)
    fig.tight_layout(); save(fig, "Figure3_AccuracySpeed", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    metrics = {m: load(args.results_dir, "metrics", m) for m in MODELS}
    speed = {m: load(args.results_dir, "speed", m) for m in MODELS}
    if all(metrics.values()):
        figure1(metrics, args.out)
        figure2(metrics, args.out)
        if all(speed.values()):
            figure3(metrics, speed, args.out)
        print(f"Figures written to {args.out}/")
    else:
        missing = [m for m in MODELS if metrics[m] is None]
        raise SystemExit(f"Missing metrics for: {missing}. Run evaluate.py first.")


if __name__ == "__main__":
    main()
