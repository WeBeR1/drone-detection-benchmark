"""benchmark_speed.py — computational-efficiency measurement.

Latency (ms/image) and FPS are averaged over 100 forward passes after 10 warm-up
iterations at 640x640, matching the manuscript protocol. Parameter count and GFLOPs
are read from the model. Report the GPU name printed here next to the numbers.
"""
import argparse
import json
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    name = args.name or os.path.splitext(os.path.basename(args.weights))[0]

    import torch
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    model = YOLO(args.weights)

    # params and GFLOPs
    info = model.info(verbose=False)  # (layers, params, gradients, GFLOPs)
    params_m = round(info[1] / 1e6, 1)
    gflops = round(info[3], 1)

    dummy = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)
    for _ in range(args.warmup):
        model.predict(dummy, imgsz=args.imgsz, verbose=False, device=device)
    if device == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=args.imgsz, verbose=False, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
    times = np.array(times)

    res = {
        "model": name,
        "device": gpu,
        "params_M": params_m,
        "GFLOPs": gflops,
        "latency_ms_mean": round(float(times.mean()), 2),
        "latency_ms_std": round(float(times.std(ddof=1)), 2),
        "FPS": round(1000.0 / float(times.mean()), 1),
    }
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, f"speed_{name}.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
