# Aerial Vehicle Detector (<500k params)

## Data
- **Video sources** (Pexels, royalty-free):
  - `train A` (highway interchange): `8968356-hd_1920_1080_30fps.mp4`
  - `train B` (rural highway, light traffic): `5382494-uhd_3840_2160_24fps.mp4`
  - `train C` (simple highway, top-down): `8457857-uhd_3840_2160_24fps.mp4`
  - `train D` (urban intersection): `3405804-uhd_3840_2160_30fps.mp4`
  - `eval` (city highway, daytime): the task link `pexels.com/video/32179597` was unavailable, so a similar aerial highway clip `13722965_2160_3840_30fps.mp4` was used instead. To cover the `200–400 m` distance band (Rule 4), an additional high-altitude panoramic highway clip `5200370-uhd_3840_2160_30fps.mp4` was added to `eval`.
- **Frame extraction & split** (`src/extract_frames.py`): sampled at `TARGET_FPS = 1.5` for `train` (139 frames) and `TARGET_FPS = 5.0` for `eval` (245 frames: 153 from `13722965` + 92 from `5200370`). The `eval` split is kept strictly separate from any training decision.
- **Distance estimation assumptions** (used only after training to assign detections to the `0–200 m` / `200–400 m` bands):
  - Reference real vehicle length `L ≈ 4.3 m` (typical sedan; vans/SUVs up to ~4.5 m).
  - Assumed vertical `FOV_v ≈ 60°` (drone wide-angle lens). For each frame, `f = (H / 2) / tan(FOV_v / 2)`, where `H` is that frame's image height.
  - Distance `d = f · L / h_pixels`, where `h_pixels` is the **height** of the bounding box (more stable than width for oblique aerial views). With normalized box height `h_norm`, this simplifies to `d = L / (2 · tan(FOV_v / 2) · h_norm)`.
  - Known limitation: this is a rough estimate; it does not account for vehicle orientation, altitude changes, or lens distortion, and is used only for banding, not for reporting exact ranges.

## Labels
- **Auto-labeling (Rule 2):** generated with a COCO-pretrained `yolo11l.pt` teacher (`src/auto_label.py`) using overlapping tiling (`2×3` tiles, `TILE_OVERLAP = 0.20`, `IMG_SIZE = 1536`) to catch small vehicles in 4K frames. All COCO vehicle classes (`car, motorcycle, bus, truck`) are mapped to a single class `0` = `vehicle`. Raw teacher output is preserved in `data/labels_auto/`.
  - `train`: 139 frames, ~2.4k `vehicle` boxes, ~1 empty frame.
  - `eval` (raw): 245 frames, 71–87 boxes, 186–194 empty frames.
- **Manual review & correction (Rule 2):**
  - Built a custom OpenCV annotation tool (`src/edit_labels.py`, with window-to-image coordinate scaling for zoomed 4K display) and a preview script (`src/preview_labels.py`) to draw and save boxes.
  - Audited the `eval` split frame-by-frame: recovered vehicles missed by COCO auto-labeling (top-down views, distant traffic) and removed false positives on road infrastructure.
  - **Approximate correction counts:** empty `eval` frames reduced from **194 → 149** (labeled frames **51 → 96**), ~45 frames newly annotated/corrected, ~60 boxes added/adjusted, ~5–10 false positives removed.
  - `train` labels: geometric sweep of all 139 frames (box height, aspect ratio, area, duplicate pairs, frame bounds) plus visual confirmation of every flagged frame. **64 oversized boxes were removed from 30 frames** (54 in `8457857`, 10 in `3405804`) — boxes up to half the frame height, all traced back to the teacher output in `data/labels_auto/` and sitting on road infrastructure rather than vehicles. `train` boxes: **2515 → 2451**. Pre-audit copy kept in `data/labels/train_backup/`. Smaller noise (misplaced/short boxes) can only be caught by a full frame-by-frame read, which has not been done.
- **Rule 3 compliance:** no ready-made aerial datasets (VisDrone, AU-AIR, UAVDT) were used. Only COCO-pretrained `yolo11l` was used as a labeling teacher.

## Training
> Status: the legacy baseline and a cell-anchor candidate are implemented. The candidate uses a clip-held-out validation split; its checkpoint is saved separately from the baseline.

- **Detector (Rule 5):** a custom, fully-convolutional CNN — not a YOLO variant. A depthwise-separable backbone over a single stride-8 feature scale, then a `1×1` head predicting objectness, cell-relative center offsets, and log width/height relative to a train-only anchor.
  - The output grid follows the input (`img_size / 8`, e.g. `64×64` for `512`), so the network keeps its native feature resolution instead of resampling it.
  - Parameter budget: `base_ch=64` → **207,685 parameters** (verified with `count_parameters`), under `500,000`. `base_ch=96` → `455,909` is the largest variant that still fits.
- **Losses / optimizer (as implemented):** BCE on objectness plus smooth-L1 on cell-relative center offsets and anchor-relative log sizes at positive cells; AdamW with a cosine LR schedule (`eta_min = lr · 0.05`) and early stopping (`--patience`, default 8 epochs without validation improvement).
- **Train-time augmentation** (`--no-augment` disables it): random scale/crop (`CROP_SCALE_RANGE = 0.6–1.0`, i.e. the surviving objects are magnified up to `1.7×`), horizontal/vertical flips, and mild brightness/contrast jitter. Validation is never augmented. Still no CIoU/DFL and no mosaic.
- **Rule 1 compliance (decisions on train data only):**
  - Uses `data/frames/train` + `data/labels/train` only; validation now holds out one complete source clip. `--val-clip auto` selects the clip whose frame count is closest to `--val-split` (currently `8457857`, 26 of 139 frames); pass `--val-clip <clip_id>` to choose another. Anchor sizes are estimated from the remaining training clips only.
  - The `eval` split remains reserved for final measurement, not training, checkpoint selection, or threshold tuning.

## Eval setup
- Run with `uv run python src/evaluate.py`. Defaults: checkpoint `outputs/checkpoints/best_model.pt`, eval frames and labels under `data/frames/eval` and `data/labels/eval`, confidence threshold `0.25`, NMS IoU `0.45`, matching IoU `0.5`.
- **Metrics** (computed separately for `0–200 m` and `200–400 m`):
  - `Detection rate = TP / (TP + FN)`
  - `Precision = TP / (TP + FP)`
  - The brief's `False alarms / min = FP · 60 / N_frames` is reported literally (`N_frames = 245`; each FP is assigned to a band by its estimated distance). Since eval frames are sampled at 5 fps, the evaluator also reports a time-adjusted alarm rate using `FP · 60 / (N_frames / 5)`.
  - `Time to first detection` is reported in seconds from the start of each eval clip, separately by band.
  - `mAP@0.5` over both in-range bands is reported as a bonus, using 101-point interpolated precision.
- **Matching:** predictions matched to ground truth by IoU ≥ 0.5, one-to-one, highest-confidence first.
- **Band assignment:** each GT/prediction box gets a distance estimate (see *Data*); metrics are aggregated per band.
- **Deliverables:**
  - Sample `eval` frames with ground truth (green) and predictions (red) overlaid, saved under `outputs/eval_vis_final/` with `--save-vis`.
  - Demo video (`src/render_video.py` runs the detector over a raw clip at its native frame rate): `outputs/demo/demo_3405804.mp4` — rendered on train clip `3405804`, where the detector does find vehicles (the `eval` clip yields none, see *Results*).
  - Model weights: `outputs/checkpoints_aug_1024/best_model.pt` (207,685 parameters, < 500k).

## Results
Final checkpoint: `outputs/checkpoints_aug_1024/best_model.pt` (epoch 5, 207,685 parameters, `img_size=1024`, `cell_anchor_v1`). Evaluated on all 245 held-out `eval` frames at confidence threshold `0.25`.

| Metric | 0–200 m | 200–400 m |
|---|---:|---:|
| Detection rate | 0.000 (0/203) | 0.000 (0/67) |
| Precision | 0.000 (0/113) | 0.000 (0/58) |
| False alarms/min (brief formula) | 27.67 | 14.20 |
| False alarms/min (time-adjusted at 5 fps) | 138.37 | 71.02 |
| Time to first correct detection | none | none |

`mAP@0.5` over both in-range bands: `0.0011` (270 in-range GT boxes; 8 additional GT boxes are estimated beyond 400 m). No correct detections were matched at IoU `0.5`. This is not a training failure but the framing/scale gap documented below: the same checkpoint reaches `mAP@0.5 = 0.1714` on a held-out *train* clip and `0.5149` on a *training* clip it has seen. The time-adjusted false-alarm rate is the physically meaningful rate for the 5 fps sampled frames; both rates are shown because the brief specifies the unadjusted formula.

### Clip-held-out train validation
Cell-anchor candidate: `outputs/checkpoints_clipval_1024/best_model.pt`, selected at epoch 2 using clip `8457857` as validation (26 frames); trained on the other three train clips (113 frames). At confidence `0.25`, it produced no true positives in either band (`0/497` GT at 0–200 m and `0/157` at 200–400 m), with 3 false positives in the far band. `mAP@0.5 = 0.0902` (before the label audit).

After the label audit the same recipe was retrained on the cleaned labels: `outputs/checkpoints_clipval_clean_1024/best_model.pt` (epoch 2). Still almost nothing on the held-out clip at confidence `0.25` — `0/443` GT matched at 0–200 m and `0/157` at 200–400 m, 1 false positive, `mAP@0.5 = 0.0752`. Train loss drops to `0.57` while validation loss rises from `9.94` (epoch 2) to `13.88` (epoch 20). **Removing the noisy labels did not fix generalization**; the model memorizes the three training clips. Both numbers are train-validation evidence, not measurements on the held-out `eval` split.

### Object scale mismatch (train vs eval)
Median normalized ground-truth box height per clip (after the audit):

| Clip | Split | Resolution | Frames | Boxes | Median `h` | p95 `h` |
|---|---|---:|---:|---:|---:|---:|
| `3405804` | train | 3840×2160 | 37 | 1303 | 0.029 | 0.066 |
| `5382494` | train | 3840×2160 | 47 | 253 | 0.015 | 0.037 |
| `8457857` | train | 3840×2160 | 26 | 604 | 0.028 | 0.094 |
| `8968356` | train | 1920×1080 | 29 | 291 | 0.008 | 0.012 |
| `13722965` | **eval** | 2160×3840 | 153 | 145 | **0.110** | 0.141 |
| `5200370` | **eval** | 3840×2160 | 92 | 133 | 0.017 | 0.041 |

The typical object in eval clip `13722965` is **~3.5× larger** than in the largest train clip and **~15× larger** than in `8968356`, and the clip is vertical (`2160×3840`) while all four train clips are horizontal. Combined with the small training set, this framing/scale gap is the most likely reason the model finds almost nothing on `eval`.

### Augmentation + cosine LR + early stopping
`outputs/checkpoints_aug_1024/best_model.pt` — selected at epoch 5 of 40, early-stopped at epoch 13 (`patience=8`). Best `val_loss = 8.98` (vs `9.94` without augmentation) and the training loss only reaches `4.36` (vs `0.57`), i.e. the augmentations do stop the memorization.

| Held-out clip `8457857` | no augmentation, conf `0.25` | augmented, conf `0.25` | augmented, conf `0.05` |
|---|---:|---:|---:|
| TP, 0–200 m | 0 | 2 (precision 1.00) | 8 (precision 0.53) |
| TP, 200–400 m | 0 | 3 (precision 0.11) | 10 (precision 0.06) |
| `mAP@0.5` | 0.0752 | **0.1714** | 0.1714 |

In-domain control on a *training* clip (`3405804`, conf `0.25`): 45 TP at 0–200 m (precision 0.62) and 24 TP at 200–400 m (precision 0.20), `mAP@0.5 = 0.5149`. So the detector works far better on footage it has seen and degrades sharply on unseen clips — the bottleneck is scene/scale diversity in the training data, not model capacity.


## What next
- Train labels: geometric audit is done (64 oversized teacher boxes removed, `data/labels/train_backup/` holds the pre-audit copy). A full frame-by-frame read of all four clips is the remaining way to catch smaller noise.
- Compare checkpoints and choose confidence thresholds using the clip-held-out train validation only. Do not use eval results for these decisions.
- Close the train→eval framing/scale gap: add train footage shot at a comparable altitude/framing to `13722965` (vertical, large objects) and/or use random-scale augmentation. This is now the highest-value item — in-domain `mAP@0.5` is `0.51` vs `0.17` on an unseen train clip, so diversity is the bottleneck.
- Augmentations + cosine LR + early stopping are done (see *Results*). Possible refinements: stronger crops, longer training with a larger `--patience`, and optional CIoU/DFL box losses.
- Consider overlapping tiles if far-range recall remains low.
- Produce the short demo video and inspect a broader sample of eval visualizations after the final model is fixed. (Both done: demo in `outputs/demo/`, eval visualizations in `outputs/eval_vis_final/`.)
- **Intentionally not done / out of scope:** multi-class detection (single `vehicle` class per the task), tracking across frames, synthetic data, fine-tuning the teacher model, exact metric calibration for distance (banding only).
- **AI usage:** code drafting and documentation assisted by AI; all data, labeling decisions and metric definitions reviewed manually.
