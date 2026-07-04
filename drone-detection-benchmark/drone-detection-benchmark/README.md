# Real-Time Drone Detection — Cross-Generational YOLO Benchmark

Reproducibility package for the manuscript *"Deep Neural Network Architectures for
Real-Time Drone Detection in Aerial Surveillance Systems: A Comparative Evaluation
of YOLOv7, YOLOv8, and YOLOv11"* (ETASR, manuscript ID 20391).

This repository contains the complete, runnable pipeline that produces **every**
quantitative result reported in the manuscript: detection metrics, confusion
matrices, ROC/AUC, robustness under image degradation, computational-efficiency
measurements, training/validation convergence curves, and the statistical
significance tests. It is the practical implementation requested by the reviewers
(Comments A3, A4, A6, H4, H5).

> The code here is what generates the numbers. Run it on the dataset and report the
> values it prints — do not transcribe numbers from anywhere else.

---

## 1. Dataset

YOLO Drone Detection Dataset (Kaggle):
`https://www.kaggle.com/datasets/muki2003/yolo-drone-detection-dataset`

- Single class: `drone`
- Predefined split: 1,012 training images / 347 validation images
- Annotation format: normalized YOLO `.txt` (one box per line: `class cx cy w h`)

The dataset is **not redistributed** in this repository. On Kaggle it mounts
automatically at `/kaggle/input/yolo-drone-detection-dataset/`. Locally, download it
with the Kaggle CLI:

```bash
kaggle datasets download -d muki2003/yolo-drone-detection-dataset
unzip yolo-drone-detection-dataset.zip -d ./dataset
```

`src/prepare_data.py` auto-detects the folder layout (train/valid/test), so you do
not need to know the exact directory names in advance.

## 2. Environment

```bash
python -m pip install -r requirements.txt
```

Reference environment (matches the manuscript): Ubuntu 22.04, Python 3.10,
PyTorch 2.6, CUDA 12.4, Ultralytics 8.3.x, single NVIDIA L4 GPU (24 GB).
`scripts/freeze_env.sh` writes the exact resolved versions to `environment.txt`
so the precise Ultralytics/PyTorch build can be cited in the paper.

## 3. Models and frameworks

| Model     | Framework                              | Pretrained weights |
|-----------|----------------------------------------|--------------------|
| YOLOv8x   | Ultralytics                            | `yolov8x.pt`       |
| YOLOv11x  | Ultralytics                            | `yolo11x.pt`       |
| YOLOv7x   | official `WongKinYiu/yolov7` repository | `yolov7x.pt`       |

YOLOv8x and YOLOv11x are trained through the unified `src/train_ultralytics.py`.
YOLOv7x is trained with its official repository; the exact commands are in
`scripts/train_yolov7.sh`. All three are then evaluated through the **same**
framework-agnostic evaluator (`src/evaluate.py`), so the metrics, confusion
matrices, and ROC/AUC are computed identically for every model.

## 4. Reproducibility settings (fixed)

These are set in `src/seeds.py` and applied to every run:

- `SEED = 0` for the primary reported run; `SEEDS = [0, 1, 2, 3, 4]` for the
  five repeated runs used in the statistical tests.
- Python / NumPy / PyTorch seeded; `torch.use_deterministic_algorithms(True)`;
  cuDNN deterministic, `benchmark=False`.
- Training: `imgsz=640`, `epochs=50`, `batch=16`, optimizer `AdamW`,
  `lr0=1e-3`, cosine schedule (`cos_lr=True`, `lrf=0.01` → final LR `1e-5`),
  `warmup_epochs=3`. Momentum and weight decay at framework defaults.

> After the primary run, report **`SEED = 0`** in the manuscript (Comment A3),
> or change it here and report whatever you use.

## 5. How to run (end to end)

On Kaggle, open `notebooks/drone_benchmark_kaggle.ipynb`, attach the dataset, set
the accelerator to GPU, and Run All. Locally / on a server:

```bash
# 0. resolve environment versions for the paper
bash scripts/freeze_env.sh

# 1. build data.yaml and print dataset statistics (Comment A6)
python src/prepare_data.py --root ./dataset --out data/data.yaml --stats-out results/dataset_stats.json

# 2. train YOLOv8x and YOLOv11x (primary run, seed 0)  (Comments A3, H4)
python src/train_ultralytics.py --model yolov8x.pt  --data data/data.yaml --seed 0
python src/train_ultralytics.py --model yolo11x.pt   --data data/data.yaml --seed 0
#    YOLOv7x (official repo):
bash scripts/train_yolov7.sh

# 3. evaluate all models: metrics, confusion matrix, ROC/AUC  (Comment A4)
python src/evaluate.py --weights runs/yolov8x_seed0/weights/best.pt --data data/data.yaml --name yolov8x
python src/evaluate.py --weights runs/yolo11x_seed0/weights/best.pt --data data/data.yaml --name yolov11x
python src/evaluate.py --weights yolov7/runs/train/yolov7x/weights/best.pt --data data/data.yaml --name yolov7x --framework yolov7

# 4. robustness under degradation, 5 runs each  (Comment A4)
python src/robustness.py --weights runs/yolo11x_seed0/weights/best.pt --data data/data.yaml --name yolov11x

# 5. inference speed / latency / FPS
python src/benchmark_speed.py --weights runs/yolo11x_seed0/weights/best.pt

# 6. repeated runs for statistics (seeds 0..4), then paired test + bootstrap CI  (Comment H5)
for s in 0 1 2 3 4; do
  python src/train_ultralytics.py --model yolo11x.pt --data data/data.yaml --seed $s
  python src/train_ultralytics.py --model yolov8x.pt --data data/data.yaml --seed $s
done
python src/significance_test.py --runs-glob "runs/*_seed*/results.csv" --per-image results/per_image_ap.csv

# 7. convergence curves from the real logs  (Comment H4)
python src/plot_convergence.py yolov7x:yolov7/runs/train/yolov7x/results.csv \
                               yolov8x:runs/yolov8x_seed0/results.csv \
                               yolov11x:runs/yolo11x_seed0/results.csv

# 8. regenerate Figures 1-3 from the real metrics  (Consistency Note)
python src/make_figures.py --metrics results/metrics_summary.json
```

## 6. Outputs that fill the manuscript placeholders

`run_all.sh` (or the final notebook cell) prints a single **MANUSCRIPT VALUES**
block that maps each `<...>` / `[...]` placeholder to a computed value:

| Manuscript placeholder | Produced by | File |
|---|---|---|
| seed = `<value>` | `src/seeds.py` (SEED) | — |
| framework version, commit hash | `scripts/freeze_env.sh` | `environment.txt` |
| resolution range, size distribution, license | `src/prepare_data.py` | `results/dataset_stats.json` |
| mAP/precision/recall/F1, AUC-ROC | `src/evaluate.py` | `results/metrics_summary.json` |
| confusion-matrix counts | `src/evaluate.py` | `results/confusion_<model>.json` |
| robustness (noise/blur/low-light) | `src/robustness.py` | `results/robustness_<model>.json` |
| latency / FPS / params / GFLOPs | `src/benchmark_speed.py` | `results/speed_<model>.json` |
| N, Δ, p, Cohen's d, 95% CI | `src/significance_test.py` | `results/significance.json` |
| convergence figure | `src/plot_convergence.py` | `Figure_convergence.{pdf,png}` |
| Figures 1-3 | `src/make_figures.py` | `figures/Figure{1,2,3}.{pdf,png}` |

## 7. Repository / archival

After a successful run, push this repository to GitHub and mint a Zenodo DOI
(GitHub → Zenodo integration, then create a release). Put the GitHub URL and the
Zenodo DOI into the manuscript's Reproducibility subsection (Comment A3).

## 8. License

Code: MIT (see `LICENSE`). The dataset retains its original Kaggle license; verify
its terms before reproducing sample images in the paper (Comment A6).
