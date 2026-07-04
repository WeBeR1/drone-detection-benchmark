# Publishing the trained weights to GitHub Releases — 3 steps

The weights (`best.pt`) exist only after you train the models; they are ~110–220 MB
each and cannot be committed to the repo (GitHub caps files at 100 MB), so they go
into a Release as attached assets.

## Step 1 — after training, collect the weights
From the repository root (on Kaggle: a new notebook cell with a leading `!`):

    python release_tools/collect_weights_for_release.py

This creates `release_assets/` containing:
  - yolov7x_best.pt, yolov8x_best.pt, yolov11x_best.pt   (renamed, unambiguous)
  - SHA256SUMS.txt        (integrity checksums)
  - WEIGHTS_MANIFEST.md   (human-readable table)

If a file is found in a non-standard path, pass it explicitly, e.g.:
    python release_tools/collect_weights_for_release.py \
        --v11 runs/yolo11x_seed0/weights/best.pt

## Step 2 — download release_assets/ (Kaggle: right panel → Output → Download)

## Step 3 — create the release
GitHub repo → **Releases** → **Draft a new release** → tag `v1.0` →
paste `RELEASE_NOTES.md` into the description →
drag the three `.pt` files + `SHA256SUMS.txt` into **Attach binaries** → **Publish**.

One-line alternative if the GitHub CLI is installed (run from the repo root):
    gh release create v1.0 release_assets/*_best.pt release_assets/SHA256SUMS.txt \
       --title "Trained weights (YOLOv7x / YOLOv8x / YOLOv11x)" \
       --notes-file release_tools/RELEASE_NOTES.md

Anyone can then verify the download with:  sha256sum -c SHA256SUMS.txt
