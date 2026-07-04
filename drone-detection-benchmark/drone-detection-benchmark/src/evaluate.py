"""evaluate.py — single, framework-agnostic evaluator applied identically to
YOLOv7x, YOLOv8x, and YOLOv11x (the "matched protocol" emphasised in the paper).

It computes, from raw predictions and ground truth:
  * mAP@0.5 and mAP@0.5:0.95           (standard all-points AP)
  * Precision, Recall, F1 at conf=0.25 (operating point)
  * the binary ROC curve and AUC-ROC   (Comment A4 reduction)
  * the drone-vs-background confusion matrix at conf=0.25

ROC / confusion reduction (exactly as stated in the revised Section 2.5):
  Predictions are matched to ground-truth boxes at IoU >= 0.5.
  - Positives  = ground-truth drone instances. A GT's score is the confidence of
    its matched prediction (0 if never matched).
  - Negatives  = predictions that match no GT ("background candidates"); each is a
    negative sample scored by its own confidence.
  Sweeping the confidence threshold t:
      TPR(t) = #{GT matched with conf >= t} / N_pos
      FPR(t) = #{background candidates with conf >= t} / N_neg
  AUC-ROC is the trapezoidal area under (FPR, TPR). The confusion matrix at t=0.25
  is [[TP, FN],[FP, TN]] with TN = N_neg - FP.

Inputs:
  --framework ultralytics  -> loads --weights and predicts on the val set
  --framework yolov7       -> reads predicted YOLO txts (cls cx cy w h conf) from
                              --pred-dir (produced by yolov7 detect.py --save-conf)
"""
import argparse
import json
import os
import sys
from glob import glob

import numpy as np
import yaml

try:  # numpy>=2.0 renamed trapz -> trapezoid
    from numpy import trapezoid as _trapz
except ImportError:
    from numpy import trapz as _trapz

CONF_FLOOR = 0.001   # enumerate detections down to this confidence
OP_CONF = 0.25       # operating point for P/R/F1 and the confusion matrix
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ----------------------------- geometry --------------------------------------
def xywhn_to_xyxy(box, W, H):
    cx, cy, w, h = box
    return [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ----------------------------- data loading ----------------------------------
def list_val_images(data_yaml):
    d = yaml.safe_load(open(data_yaml))
    root = d.get("path", ".")
    val = d["val"]
    val_dir = val if os.path.isabs(val) else os.path.join(root, val)
    imgs = [p for ext in IMG_EXT for p in glob(os.path.join(val_dir, f"*{ext}"))]
    return sorted(imgs)


def load_gt(img_path, W, H):
    lp = (os.path.dirname(img_path).replace(os.sep + "images", os.sep + "labels")
          + os.sep + os.path.splitext(os.path.basename(img_path))[0] + ".txt")
    boxes = []
    if os.path.exists(lp):
        for ln in open(lp):
            p = ln.split()
            if len(p) >= 5:
                boxes.append(xywhn_to_xyxy([float(x) for x in p[1:5]], W, H))
    return boxes


def load_pred_txt(img_path, pred_dir, W, H):
    fp = os.path.join(pred_dir, os.path.splitext(os.path.basename(img_path))[0] + ".txt")
    out = []
    if os.path.exists(fp):
        for ln in open(fp):
            p = ln.split()
            if len(p) >= 6:  # cls cx cy w h conf
                box = xywhn_to_xyxy([float(x) for x in p[1:5]], W, H)
                out.append((box, float(p[5])))
    return out


# ----------------------------- AP computation --------------------------------
def average_precision(all_preds, n_gt, iou_thr):
    """all_preds: list of (conf, is_tp) sorted later; standard all-points AP."""
    if n_gt == 0:
        return 0.0
    preds = sorted(all_preds, key=lambda x: -x[0])
    tp = np.array([p[1] for p in preds], dtype=float)
    fp = 1.0 - tp
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    recall = tpc / (n_gt + 1e-12)
    precision = tpc / (tpc + fpc + 1e-12)
    # all-points interpolation (area under PR curve)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def match_at_iou(preds, gts, iou_thr):
    """Greedy match predictions (sorted by conf desc) to GT at iou_thr.
    Returns list of (conf, is_tp) and the count of matched GT."""
    preds = sorted(preds, key=lambda x: -x[1])
    used = [False] * len(gts)
    out = []
    for box, conf in preds:
        best, best_j = iou_thr, -1
        for j, g in enumerate(gts):
            if used[j]:
                continue
            v = iou(box, g)
            if v >= best:
                best, best_j = v, j
        if best_j >= 0:
            used[best_j] = True
            out.append((conf, 1))
        else:
            out.append((conf, 0))
    return out, sum(used)


# ----------------------------- main evaluation -------------------------------
def evaluate(images, predict_fn, name, out_dir):
    iou_thrs = np.round(np.arange(0.5, 0.96, 0.05), 2)
    ap_per_thr = {float(t): [] for t in iou_thrs}
    n_gt_total = 0

    # operating-point counters and ROC samples
    gt_scores = []            # score of each GT (0 if unmatched)  -> positives
    neg_scores = []           # confidence of each background candidate -> negatives
    per_image_ap = []         # AP@0.5 per image (for bootstrap CI)
    tp25 = fp25 = fn25 = 0

    from PIL import Image
    for ip in images:
        with Image.open(ip) as im:
            W, H = im.size
        gts = load_gt(ip, W, H)
        preds = predict_fn(ip, W, H)            # list of (box_xyxy, conf)
        n_gt_total += len(gts)

        # AP over IoU thresholds (accumulated globally)
        for t in iou_thrs:
            matches, _ = match_at_iou(preds, gts, float(t))
            ap_per_thr[float(t)].extend(matches)
        # per-image AP@0.5 for bootstrap
        m05, _ = match_at_iou(preds, gts, 0.5)
        per_image_ap.append(average_precision(m05, len(gts), 0.5))

        # ROC reduction at IoU>=0.5: match GT to best detection
        used = [False] * len(preds)
        for g in gts:
            best, best_k = 0.5, -1
            for k, (box, conf) in enumerate(preds):
                if used[k]:
                    continue
                v = iou(box, g)
                if v >= best:
                    best, best_k = v, k
            if best_k >= 0:
                used[best_k] = True
                gt_scores.append(preds[best_k][1])     # matched conf
            else:
                gt_scores.append(0.0)                  # never detected
        for k, (box, conf) in enumerate(preds):
            if not used[k]:
                neg_scores.append(conf)                # background candidate

        # operating-point confusion (conf=0.25)
        op_preds = [(b, c) for (b, c) in preds if c >= OP_CONF]
        m_op, matched = match_at_iou(op_preds, gts, 0.5)
        tp25 += matched
        fp25 += sum(1 for c, is_tp in m_op if is_tp == 0)
        fn25 += len(gts) - matched

    # --- aggregate metrics ---
    ap50 = average_precision(ap_per_thr[0.5], n_gt_total, 0.5)
    ap5095 = float(np.mean([average_precision(ap_per_thr[float(t)], n_gt_total, t)
                            for t in iou_thrs]))
    precision = tp25 / (tp25 + fp25 + 1e-12)
    recall = tp25 / (tp25 + fn25 + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    # --- ROC / AUC from the binary reduction ---
    pos = np.array(gt_scores)
    neg = np.array(neg_scores) if len(neg_scores) else np.array([0.0])
    thresholds = np.unique(np.concatenate(([0.0], pos, neg, [1.0])))[::-1]
    tpr, fpr = [], []
    for t in thresholds:
        tpr.append(np.mean(pos >= t) if len(pos) else 0.0)
        fpr.append(np.mean(neg >= t) if len(neg) else 0.0)
    tpr, fpr = np.array(tpr), np.array(fpr)
    order = np.argsort(fpr)
    auc = float(_trapz(tpr[order], fpr[order]))

    # confusion at conf=0.25 (drone vs background)
    fp_op = int(np.sum(neg >= OP_CONF))
    tn_op = int(len(neg) - fp_op)
    confusion = {"TP": int(tp25), "FN": int(fn25), "FP": int(fp_op), "TN": tn_op}

    os.makedirs(out_dir, exist_ok=True)
    metrics = {
        "model": name,
        "mAP@0.5": round(ap50, 4),
        "mAP@0.5:0.95": round(ap5095, 4),
        "precision@0.25": round(precision, 4),
        "recall@0.25": round(recall, 4),
        "F1@0.25": round(f1, 4),
        "AUC_ROC": round(auc, 4),
        "n_gt": int(n_gt_total),
    }
    json.dump({**metrics, "confusion": confusion,
               "roc": {"fpr": fpr[order].tolist(), "tpr": tpr[order].tolist()}},
              open(os.path.join(out_dir, f"metrics_{name}.json"), "w"), indent=2)
    np.savetxt(os.path.join(out_dir, f"per_image_ap_{name}.csv"),
               np.array(per_image_ap), delimiter=",", header="ap50", comments="")
    print(json.dumps(metrics, indent=2))
    print(f"Confusion (conf={OP_CONF}): {confusion}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True, help="model label, e.g. yolov11x")
    ap.add_argument("--framework", default="ultralytics",
                    choices=["ultralytics", "yolov7"])
    ap.add_argument("--weights", help="weights file (ultralytics)")
    ap.add_argument("--pred-dir", help="predicted-label dir (yolov7)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    images = list_val_images(args.data)
    if not images:
        raise SystemExit("No validation images found via data.yaml")

    if args.framework == "ultralytics":
        from ultralytics import YOLO
        model = YOLO(args.weights)

        def predict_fn(ip, W, H):
            r = model.predict(ip, conf=CONF_FLOOR, iou=0.7, verbose=False)[0]
            out = []
            for b, c in zip(r.boxes.xyxy.cpu().numpy(),
                            r.boxes.conf.cpu().numpy()):
                out.append((b.tolist(), float(c)))
            return out
    else:
        if not args.pred_dir:
            raise SystemExit("--pred-dir is required for --framework yolov7")

        def predict_fn(ip, W, H):
            return load_pred_txt(ip, args.pred_dir, W, H)

    evaluate(images, predict_fn, args.name, args.out)


if __name__ == "__main__":
    main()
