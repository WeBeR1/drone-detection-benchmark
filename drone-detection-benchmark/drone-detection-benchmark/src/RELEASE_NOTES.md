# Trained weights — YOLOv7x / YOLOv8x / YOLOv11x

Trained model weights (`best.pt` — the checkpoint with the highest validation
mAP@0.5) for the cross-generational drone-detection benchmark accompanying ETASR
manuscript 20391.

These files are attached here as release assets because they exceed GitHub's
100 MB per-file limit and cannot be committed to the repository directly.

## Assets

| File | Model | Framework |
|---|---|---|
| `yolov7x_best.pt` | YOLOv7x | official `WongKinYiu/yolov7` |
| `yolov8x_best.pt` | YOLOv8x | Ultralytics |
| `yolov11x_best.pt` | YOLOv11x | Ultralytics |
| `SHA256SUMS.txt` | checksums for the three files above | — |

## Training summary

- Dataset: YOLO Drone Detection Dataset (Kaggle), predefined split 1,012 / 347.
- Protocol (identical for all models): imgsz 640, 50 epochs, batch 16, AdamW,
  lr0 = 1e-3, cosine decay to 1e-5, 3 warm-up epochs, seed = 0, deterministic.
- COCO-pretrained initialisation for every model.

## Verify integrity

```bash
sha256sum -c SHA256SUMS.txt
```

## Reproduce / evaluate

Full runnable pipeline in the repository:
`https://github.com/WeBeR1/drone-detection-benchmark`

```bash
python src/evaluate.py --weights yolov11x_best.pt --data data/data.yaml --name yolov11x
```
