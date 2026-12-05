# Aerial Vehicle Detector (<500k params)

## Data
- **Video sources:**
  - `train A–D`: `8968356-hd_1920_1080_30fps.mp4`, `5382494-uhd_3840_2160_24fps.mp4`, `8457857-uhd_3840_2160_24fps.mp4`, `3405804-uhd_3840_2160_30fps.mp4`.
  - `eval`: `13722965_2160_3840_30fps.mp4` (covers `0–200 m`) plus an additional high-altitude panoramic highway clip `5200370-uhd_3840_2160_30fps.mp4` added so the `200–400 m` distance band also has vehicles (Rule 4).
- **Frame extraction & split:** extracted at `TARGET_FPS = 1.5` for `train` (139 frames total) and `TARGET_FPS = 5.0` for `eval` (245 frames total: 153 + 92), keeping `eval` strictly separate from training decisions.
- **Distance estimation assumptions:** estimated from bounding box size in pixels, reference vehicle length (~4.3–4.5 m), and assumed camera FOV.

## Labels
- **Initial auto-labeling:** generated with pretrained `yolo11l.pt` using overlapping tiling (`src/auto_label.py`) to detect small aerial vehicles and map all vehicle classes into a single `vehicle` class (raw backup preserved in `data/labels_auto/`):
  - `train`: 139 frames, 2,516 `vehicle` boxes, 3 empty frames.
  - `eval` (raw auto-labels): 245 frames, 71 `vehicle` boxes, 194 empty frames.
- **Manual review & correction:**
  - Built and updated a custom OpenCV annotation tool (`src/edit_labels.py` / `src/edit_labels_v2.py` with window-to-image coordinate scaling) and visual preview script (`src/preview_labels.py`) to audit bounding boxes directly on 4K frames.
  - Conducted a manual audit of the `eval` split to recover vehicles missed by COCO auto-labeling (especially top-down views and distant traffic) and remove false detections, reducing empty frames in `eval` from **194 to 149** (expanding labeled frames from **51 to 96**, ~45+ frames newly annotated/corrected, ~60+ boxes added/adjusted, and ~5–10 false positives removed).
  - Kept `eval` ground truth strictly isolated for final evaluation only, without using it for model architecture or hyperparameter tuning.

## Training
- Base architecture, exact modifications made to stay under `< 500,000` parameters, and final parameter count.
- How the checkpoint, confidence threshold, and training duration were selected (on training data only, without using `eval`).

## Eval setup
- Metrics computed separately for `0–200 m` and `200–400 m` (`Detection rate`, `Precision`, `False alarms / min`, `Time to first detection`, bonus `mAP@0.5`).
- **`False alarms / min` calculation:** computed per distance band using `FP * 60 / N_frames` (where `N_frames = 245` is the total number of evaluated frames, and each false positive `FP` is assigned to `0–200 m` or `200–400 m` based on its estimated distance from bounding box pixel size).
- Locations of sample evaluation frames (`predictions` vs `ground truth`), the demo video, and the model weights.

## Results
- Metrics table for `0–200 m` and `200–400 m` + an honest analysis of errors and limitations.

## What next
- What was intentionally left out and why, AI usage disclosure (if applicable), and next steps for improvement.