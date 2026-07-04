#!/usr/bin/env python3
"""collect_weights_for_release.py

Run this AFTER training (on Kaggle or locally). It finds each model's best.pt,
copies them into one folder with unambiguous names, writes SHA-256 checksums and
a manifest, and prints the exact GitHub-release command. Then you download the
folder and attach the files to a GitHub Release (they are too large to commit
directly — GitHub's per-file limit is 100 MB).

Usage (auto-detect the standard run folders):
    python collect_weights_for_release.py

Or point it at specific files:
    python collect_weights_for_release.py \
        --v7 yolov7/runs/train/yolov7x/weights/best.pt \
        --v8 runs/yolov8x_seed0/weights/best.pt \
        --v11 runs/yolo11x_seed0/weights/best.pt
"""
import argparse
import glob
import hashlib
import os
import shutil

# where each model's best.pt usually lands, in priority order
DEFAULT_GLOBS = {
    "yolov7x":  ["yolov7/runs/train/*7x*/weights/best.pt", "**/*yolov7x*/weights/best.pt"],
    "yolov8x":  ["runs/*yolov8x*seed0*/weights/best.pt", "runs/*8x*/weights/best.pt"],
    "yolov11x": ["runs/*yolo11x*seed0*/weights/best.pt", "runs/*11x*/weights/best.pt"],
}


def first_match(patterns):
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        if hits:
            return hits[0]
    return None


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7"); ap.add_argument("--v8"); ap.add_argument("--v11")
    ap.add_argument("--out", default=os.environ.get("RELEASE_OUT", "release_assets"))
    args = ap.parse_args()

    explicit = {"yolov7x": args.v7, "yolov8x": args.v8, "yolov11x": args.v11}
    os.makedirs(args.out, exist_ok=True)

    rows, found = [], 0
    for model in ("yolov7x", "yolov8x", "yolov11x"):
        src = explicit[model] or first_match(DEFAULT_GLOBS[model])
        if not src or not os.path.isfile(src):
            print(f"[!] {model}: best.pt NOT found — train it first or pass --{model[4:]} <path>")
            continue
        dst = os.path.join(args.out, f"{model}_best.pt")
        shutil.copy2(src, dst)
        size_mb = os.path.getsize(dst) / 1e6
        digest = sha256(dst)
        rows.append((f"{model}_best.pt", model, size_mb, digest, src))
        found += 1
        print(f"[ok] {model:9} <- {src}  ({size_mb:.1f} MB)")

    if not rows:
        raise SystemExit("No weights found. Nothing to release yet.")

    # SHA256SUMS.txt (standard `sha256sum -c` format)
    with open(os.path.join(args.out, "SHA256SUMS.txt"), "w") as f:
        for name, _m, _s, digest, _src in rows:
            f.write(f"{digest}  {name}\n")

    # human-readable manifest
    with open(os.path.join(args.out, "WEIGHTS_MANIFEST.md"), "w") as f:
        f.write("# Trained weights — manifest\n\n")
        f.write("| File | Model | Size (MB) | SHA-256 |\n|---|---|---|---|\n")
        for name, model, size, digest, _src in rows:
            f.write(f"| `{name}` | {model} | {size:.1f} | `{digest}` |\n")

    print(f"\nReady in ./{args.out}/ :")
    for name, *_ in rows:
        print(f"   {name}")
    print("   SHA256SUMS.txt")
    print("   WEIGHTS_MANIFEST.md")

    print("\n--- Option A: one command (needs the GitHub CLI `gh`, run from the repo) ---")
    assets = " ".join(f"{args.out}/{r[0]}" for r in rows)
    print(f'gh release create v1.0 {assets} {args.out}/SHA256SUMS.txt \\')
    print('   --title "Trained weights (YOLOv7x / YOLOv8x / YOLOv11x)" \\')
    print('   --notes-file RELEASE_NOTES.md')
    print("\n--- Option B: by hand ---")
    print("  GitHub repo -> Releases -> Draft a new release -> tag v1.0 ->")
    print(f"  drag the {found} .pt files + SHA256SUMS.txt into 'Attach binaries' -> Publish.")


if __name__ == "__main__":
    main()
