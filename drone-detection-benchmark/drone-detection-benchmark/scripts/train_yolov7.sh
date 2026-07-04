#!/usr/bin/env bash
# YOLOv7x training via the official repository, under the same protocol as the
# Ultralytics models (imgsz 640, 50 epochs, batch 16). YOLOv7 is not part of
# Ultralytics, so it is trained here and then scored through src/evaluate.py so
# that all three models are evaluated identically.
#
# Usage: bash scripts/train_yolov7.sh [SEED] [DATA_YAML]
set -e
SEED=${1:-0}

git clone https://github.com/WongKinYiu/yolov7.git
cd yolov7
COMMIT=$(git rev-parse HEAD)
echo "YOLOv7 commit: $COMMIT   <-- report this hash in the manuscript (Comment A3)"
pip install -r requirements.txt
wget -q https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7x.pt

# data_yolov7.yaml must point train/val to the SAME image folders as data/data.yaml.
python train.py --workers 8 --device 0 --batch-size 16 --epochs 50 \
  --img 640 640 --data ../data/data_yolov7.yaml --cfg cfg/training/yolov7x.yaml \
  --weights yolov7x.pt --name yolov7x --hyp data/hyp.scratch.custom.yaml --seed "$SEED"

# Export val-set predictions WITH confidence for the matched evaluator.
VAL_DIR=$(python - <<'PY'
import yaml, os
d = yaml.safe_load(open('../data/data.yaml'))
print(os.path.join(d['path'], d['val']))
PY
)
python detect.py --weights runs/train/yolov7x/weights/best.pt --img 640 \
  --conf 0.001 --source "$VAL_DIR" --save-txt --save-conf --name yolov7x_pred --nosave
echo "Predicted labels: yolov7/runs/detect/yolov7x_pred/labels/"
echo "Then: python src/evaluate.py --framework yolov7 \\"
echo "        --pred-dir yolov7/runs/detect/yolov7x_pred/labels \\"
echo "        --data data/data.yaml --name yolov7x"
