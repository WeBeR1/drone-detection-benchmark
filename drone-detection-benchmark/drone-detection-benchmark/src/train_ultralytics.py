"""train_ultralytics.py — train YOLOv8x or YOLOv11x under the fixed, reproducible
protocol described in the manuscript (Comments A3 and H4).

All hyperparameters that the manuscript reports are set explicitly here so the run
is fully specified: imgsz=640, epochs=50, batch=16, AdamW, lr0=1e-3, cosine decay
to 1e-5 (lrf=0.01), 3 warm-up epochs, deterministic execution.

Ultralytics writes `results.csv` (per-epoch losses and validation mAP) into the run
directory; that file is consumed later by plot_convergence.py and significance_test.py.

Usage:
    python src/train_ultralytics.py --model yolov8x.pt --data data/data.yaml --seed 0
    python src/train_ultralytics.py --model yolo11x.pt --data data/data.yaml --seed 0
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from seeds import seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="pretrained weights: yolov8x.pt or yolo11x.pt")
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--project", default="runs")
    args = ap.parse_args()

    seed_everything(args.seed)
    from ultralytics import YOLO

    stem = os.path.splitext(os.path.basename(args.model))[0]  # yolov8x / yolo11x
    run_name = f"{stem}_seed{args.seed}"

    model = YOLO(args.model)  # loads COCO-pretrained weights
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        optimizer="AdamW",
        lr0=1e-3,
        lrf=0.01,          # final LR = lr0 * lrf = 1e-5
        cos_lr=True,
        warmup_epochs=3,
        seed=args.seed,
        deterministic=True,
        project=args.project,
        name=run_name,
        exist_ok=True,
        verbose=True,
    )
    print(f"\nTraining complete. Run directory: {args.project}/{run_name}")
    print(f"Per-epoch log (for convergence/statistics): "
          f"{args.project}/{run_name}/results.csv")
    print(f"Best weights: {args.project}/{run_name}/weights/best.pt")


if __name__ == "__main__":
    main()
