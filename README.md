# Aerial Vehicle Detector (<500k params)

## Data
- **Video sources** (Pexels, royalty-free):
  - `train A` (highway interchange): `8968356-hd_1920_1080_30fps.mp4`
  - `train B` (rural highway, light traffic): `5382494-uhd_3840_2160_24fps.mp4`
  - `train C` (simple highway, top-down): `8457857-uhd_3840_2160_24fps.mp4`
  - `train D` (urban intersection): `3405804-uhd_3840_2160_30fps.mp4`
  - `eval` (city highway, daytime): the task link `pexels.com/video/32179597` was unavailable, so a similar aerial highway clip `13722965_2160_3840_30fps.mp4` was used instead. To cover the `200–400 m` distance band (Rule 4), an additional high-altitude panoramic highway clip `5200370-uhd_3840_2160_30fps.mp4` was added to `eval`.
- **Frame extraction & split** (`src/extract_frames.py`): sampled at `TARGET_FPS = 1.5` for `train` (139 frames) and `TARGET_FPS = 5.0` for `eval` (245 frames: 153 from `13722965` + 92 from `5200370`). The `eval` split is kept strictly separate from any training decision.
- **Distance estimation assumptions** (used only at eval time to assign detections to the `0–200 m` / `200–400 m` bands):
  - Reference real vehicle length `L ≈ 4.3 m` (typical sedan; vans/SUVs up to ~4.5 m).
  - Focal length in pixels `f = (H / 2) / tan(FOV_v / 2)`, with image height `H = 2160` and assumed vertical `FOV_v ≈ 60°` (drone wide-angle lens).
  - Distance `d = f · L / h_pixels`, where `h_pixels` is the **height** of the bounding box (more stable than width for oblique aerial views).
  - Known limitation: this is a rough estimate; it does not account for vehicle orientation, altitude changes, or lens distortion, and is used only for banding, not for reporting exact ranges.

## Labels
- **Auto-labeling (Rule 2):** generated with a COCO-pretrained `yolo11l.pt` teacher (`src/auto_label.py`) using overlapping tiling (`2×3` tiles, `TILE_OVERLAP = 0.20`, `IMG_SIZE = 1536`) to catch small vehicles in 4K frames. All COCO vehicle classes (`car, motorcycle, bus, truck`) are mapped to a single class `0` = `vehicle`. Raw teacher output is preserved in `data/labels_auto/`.
  - `train`: 139 frames, ~2.4k `vehicle` boxes, ~1 empty frame.
  - `eval` (raw): 245 frames, 71–87 boxes, 186–194 empty frames.
- **Manual review & correction (Rule 2):**
  - Built a custom OpenCV annotation tool (`src/edit_labels.py`, with window-to-image coordinate scaling for zoomed 4K display) and a preview script (`src/preview_labels.py`) to draw and save boxes.
  - Audited the `eval` split frame-by-frame: recovered vehicles missed by COCO auto-labeling (top-down views, distant traffic) and removed false positives on road infrastructure.
  - **Approximate correction counts:** empty `eval` frames reduced from **194 → 149** (labeled frames **51 → 96**), ~45 frames newly annotated/corrected, ~60 boxes added/adjusted, ~5–10 false positives removed.
  - `train` labels were spot-checked on high-box-count and empty frames; no full manual sweep was done yet (see *What next*).
- **Rule 3 compliance:** no ready-made aerial datasets (VisDrone, AU-AIR, UAVDT) were used. Only COCO-pretrained `yolo11l` was used as a labeling teacher.

## Training
> Status: planned — the detector and `src/train.py` are the next step. No training has been run yet, so no checkpoint or final metrics exist.

- **Target (Rule 5):** a detector with **< 500,000 parameters**.
- **Planned approach:** start from a YOLO11n-style single-stage architecture (~2.6M params) and cut it down:
  - Reduce the width multiplier (channels) and depth multiplier (number of repeated blocks) in backbone, neck and head.
  - Reduce `max_channels` and the number of detection head layers if needed.
  - Verify the parameter count with a one-line summary before training (`sum(p.numel() for p in model.parameters())`).
  - Report the exact final count and which multipliers/layers were changed.
- **Rule 1 compliance (decisions on train data only):**
  - Hold out a small validation slice from `train` (e.g., one of the four train clips, or a stratified subset) for checkpoint selection and early stopping.
  - Confidence threshold, IoU threshold for NMS, and total training epochs are chosen on this train-validation split, never on `eval`.
- **Training setup** (to be implemented in `src/train.py` + `configs/train.yaml`): standard YOLO losses (box, classification, distribution focal), AdamW, cosine LR, augmentations safe for tiny aerial objects (horizontal/vertical flips, mild color jitter; no heavy crops that drop small vehicles).

## Eval setup
- **Metrics** (computed separately for `0–200 m` and `200–400 m`):
  - `Detection rate = TP / (TP + FN)`
  - `Precision = TP / (TP + FP)`
  - `False alarms / min = FP · 60 / N_frames` (`N_frames = 245`; each FP is assigned to a band by its estimated distance)
  - `Time to first detection` (seconds, from the start of the eval clip)
  - `mAP@0.5` over both bands (bonus)
- **Matching:** predictions matched to ground truth by IoU ≥ 0.5, one-to-one, highest-confidence first.
- **Band assignment:** each GT/prediction box gets a distance estimate (see *Data*); metrics are aggregated per band.
- **Deliverables (to be produced after training):**
  - Sample `eval` frames with predictions (one color) overlaid next to ground truth (another color), saved under `outputs/`.
  - A short video of the detector running on the `eval` clip.
  - Model weights (`.pt`); expected to be small given the <500k budget.

## Results
> Not yet available — training has not been run. This section will be filled with the metrics table and an honest error analysis once the detector is trained and evaluated.

## What next
- Build the <500k detector (`src/model.py`) and training loop (`src/train.py`); report the final parameter count.
- Run training with model selection on a train-only validation split.
- Implement `src/evaluate.py` and produce the metrics table, sample prediction frames, and the demo video.
- Full manual audit of the `train` split (currently only spot-checked) to reduce label noise.
- **Intentionally not done / out of scope:** multi-class detection (single `vehicle` class per the task), tracking across frames, synthetic data, fine-tuning the teacher model, exact metric calibration for distance (banding only).
- **AI usage:** code drafting and documentation assisted by AI; all data, labeling decisions and metric definitions reviewed manually.
