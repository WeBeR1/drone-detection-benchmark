"""
plot_convergence.py
-------------------
Generates the training/validation convergence figure requested by Reviewer H
(Comment H4). Run this on the ACTUAL Ultralytics `results.csv` produced during
training of each model. DO NOT fabricate these curves: they must reflect the
real logged values so that the convergence claim is genuine.

Ultralytics writes one results.csv per run, e.g.:
    runs/detect/yolov11x/results.csv
with columns such as:
    epoch, train/box_loss, train/cls_loss, train/dfl_loss,
    val/box_loss, val/cls_loss, val/dfl_loss, metrics/mAP50(B), ...

Usage:
    python plot_convergence.py yolov7x:runs/.../results.csv \
                               yolov8x:runs/.../results.csv \
                               yolov11x:runs/.../results.csv
Outputs Figure_convergence.pdf (vector) and .png (600 dpi).
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({"font.size": 18, "font.family": "DejaVu Sans",
                     "lines.linewidth": 2.6, "savefig.bbox": "tight"})
colors = {"yolov7x": "#E8403A", "yolov8x": "#1F77E0", "yolov11x": "#2CA02C"}

runs = {}
for arg in sys.argv[1:]:
    name, path = arg.split(":", 1)
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    runs[name] = df

fig, ax = plt.subplots(1, 2, figsize=(18, 7))
for name, df in runs.items():
    c = colors.get(name.lower(), None)
    # total training loss = sum of available train loss columns
    tl = [col for col in df.columns if col.startswith("train/") and "loss" in col]
    vl = [col for col in df.columns if col.startswith("val/") and "loss" in col]
    if tl:
        ax[0].plot(df["epoch"], df[tl].sum(axis=1), color=c, label=f"{name} (train)")
    if vl:
        ax[0].plot(df["epoch"], df[vl].sum(axis=1), color=c, ls="--",
                   label=f"{name} (val)")
    mcol = [col for col in df.columns if "mAP50(B)" in col or col.endswith("mAP_0.5")
            or "metrics/mAP50" in col]
    if mcol:
        ax[1].plot(df["epoch"], df[mcol[0]], color=c, label=name)

ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Total loss")
ax[0].set_title("(a) Training and validation loss")
ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Validation mAP@0.5")
ax[1].set_title("(b) Validation mAP@0.5 vs. epoch")
ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout()
for ext, dpi in (("pdf", None), ("png", 600)):
    fig.savefig(f"Figure_convergence.{ext}", dpi=dpi, facecolor="white")
print("Saved Figure_convergence.{pdf,png}")
