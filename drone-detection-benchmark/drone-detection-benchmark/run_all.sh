#!/usr/bin/env bash
# End-to-end pipeline. Run from the repository root after the dataset is available.
# Usage: bash run_all.sh [DATASET_ROOT]
set -e
ROOT=${1:-/kaggle/input/yolo-drone-detection-dataset}
mkdir -p results figures

echo "== 0. environment =="
bash scripts/freeze_env.sh || true

echo "== 1. data + statistics (A6) =="
python src/prepare_data.py --root "$ROOT" --out data/data.yaml \
  --stats-out results/dataset_stats.json

echo "== 2. train Ultralytics models, seeds 0..4 (A3, H4, H5) =="
for s in 0 1 2 3 4; do
  python src/train_ultralytics.py --model yolov8x.pt --data data/data.yaml --seed "$s"
  python src/train_ultralytics.py --model yolo11x.pt --data data/data.yaml --seed "$s"
done
echo "   (YOLOv7x: run 'bash scripts/train_yolov7.sh 0' separately, see README)"

echo "== 3. evaluate primary runs (A4) =="
python src/evaluate.py --weights runs/yolov8x_seed0/weights/best.pt \
  --data data/data.yaml --name yolov8x
python src/evaluate.py --weights runs/yolo11x_seed0/weights/best.pt \
  --data data/data.yaml --name yolov11x
# yolov7x: python src/evaluate.py --framework yolov7 \
#   --pred-dir yolov7/runs/detect/yolov7x_pred/labels --data data/data.yaml --name yolov7x

echo "== 4. robustness (A4) =="
for m in yolov8x:runs/yolov8x_seed0 yolov11x:runs/yolo11x_seed0; do
  name=${m%%:*}; dir=${m##*:}
  python src/robustness.py --weights "$dir/weights/best.pt" \
    --data data/data.yaml --name "$name"
done

echo "== 5. speed (Table IV) =="
python src/benchmark_speed.py --weights runs/yolov8x_seed0/weights/best.pt --name yolov8x
python src/benchmark_speed.py --weights runs/yolo11x_seed0/weights/best.pt --name yolov11x

echo "== 6. statistics (H5) =="
python src/significance_test.py --runs-glob "runs/*_seed*/results.csv" \
  --per-image-dir results || true

echo "== 7. convergence (H4) =="
python src/plot_convergence.py \
  yolov8x:runs/yolov8x_seed0/results.csv \
  yolov11x:runs/yolo11x_seed0/results.csv || true

echo "== 8. figures 1-3 from real metrics (Consistency Note) =="
python src/make_figures.py --results-dir results --out figures || true

echo "== 9. consolidated manuscript values =="
python src/collect_manuscript_values.py
