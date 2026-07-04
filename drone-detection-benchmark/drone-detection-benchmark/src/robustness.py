"""robustness.py — evaluate detection robustness under three image degradations,
each repeated over 5 independent runs (Comment A4):

  * Gaussian noise : additive, zero mean, sigma = 0.05 (normalized intensity)
  * Motion blur    : linear kernel, length 15 px, random orientation
  * Low light      : intensity * 0.4, then gamma = 1.5

For every (condition, run) the degraded validation set is scored with the same
mAP@0.5 computation used in evaluate.py. The reported value per condition is the
mean over the 5 runs (std is also saved).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import (average_precision, list_val_images, load_gt,  # noqa: E402
                      match_at_iou, CONF_FLOOR)
from seeds import seed_everything  # noqa: E402

N_RUNS = 5


def add_gaussian(img, rng, sigma=0.05):
    noise = rng.normal(0, sigma * 255.0, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def motion_blur(img, rng, ksize=15):
    angle = rng.uniform(0, 180)
    k = np.zeros((ksize, ksize), np.float32)
    k[ksize // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ksize / 2 - 0.5, ksize / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, M, (ksize, ksize))
    k /= k.sum() + 1e-12
    return cv2.filter2D(img, -1, k)


def low_light(img, scale=0.4, gamma=1.5):
    x = (img.astype(np.float32) / 255.0) * scale
    x = np.power(x, gamma)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def degrade(img, condition, rng):
    if condition == "gaussian_noise":
        return add_gaussian(img, rng)
    if condition == "motion_blur":
        return motion_blur(img, rng)
    if condition == "low_light":
        return low_light(img)
    return img


def map50_on_set(images, predict_fn):
    all_matches, n_gt = [], 0
    for ip in images:
        with Image.open(ip) as im:
            W, H = im.size
        gts = load_gt(ip, W, H)
        n_gt += len(gts)
        preds = predict_fn(ip, W, H)
        m, _ = match_at_iou(preds, gts, 0.5)
        all_matches.extend(m)
    return average_precision(all_matches, n_gt, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    images = list_val_images(args.data)

    def make_predict_fn(condition, rng):
        def predict_fn(ip, W, H):
            img = cv2.imread(ip)  # BGR
            img = degrade(img, condition, rng)
            r = model.predict(img, conf=CONF_FLOOR, iou=0.7, verbose=False)[0]
            return [(b.tolist(), float(c)) for b, c in
                    zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        return predict_fn

    results = {}
    # clean baseline
    clean_fn = make_predict_fn("none", np.random.default_rng(0))
    results["baseline"] = {"mean": round(map50_on_set(images, clean_fn), 4),
                           "std": 0.0, "runs": N_RUNS}
    for condition in ["gaussian_noise", "motion_blur", "low_light"]:
        vals = []
        for run in range(N_RUNS):
            seed_everything(run)
            rng = np.random.default_rng(run)
            vals.append(map50_on_set(images, make_predict_fn(condition, rng)))
        vals = np.array(vals)
        results[condition] = {"mean": round(float(vals.mean()), 4),
                              "std": round(float(vals.std(ddof=1)), 4),
                              "runs": N_RUNS}

    os.makedirs(args.out, exist_ok=True)
    json.dump(results, open(os.path.join(args.out, f"robustness_{args.name}.json"),
                            "w"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
