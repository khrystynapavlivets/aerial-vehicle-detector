# Experiments & Notes — `aerial-vehicle-detector`

## 1. Environment & tooling
- Dependencies managed via `uv` (`pyproject.toml`, `uv.lock`, `.venv`); Python `3.14` (`.python-version`).
- Linter/formatter: `ruff` (`uv run ruff format .`).
- Teacher model for labeling: COCO-pretrained `yolo11l.pt` (downloaded on first run by Ultralytics).

## 2. Data preparation (done)
- **Videos** (Pexels): 4 train + eval. The task's eval link `32179597` was dead → replaced with a similar aerial clip `13722965`. Added `5200370` to `eval` to cover the `200–400 m` band (Rule 4).
- **Frame extraction** (`src/extract_frames.py`):
  - `train`: `TARGET_FPS = 1.5` → 139 frames.
  - `eval`: `TARGET_FPS = 5.0` → 245 frames (153 + 92).
  - Output: `data/frames/{train,eval}`.
- **Distance estimation** (for eval banding only): `d = f·L / h_pixels`, `f = (H/2)/tan(FOV_v/2)`, `H=2160`, `FOV_v≈60°`, `L≈4.3 m`, `h_pixels` = box height.

## 3. Auto-labeling (done)
`src/auto_label.py`:
- `USE_TILES = True`, `TILE_ROWS = 2`, `TILE_COLS = 3`, `TILE_OVERLAP = 0.20`, `IMG_SIZE = 1536`, `CONF_THRESHOLD = 0.25`, `IOU_THRESHOLD = 0.18`.
- `VEHICLE_CLASS_IDS = {2, 3, 5, 7}` (car, motorcycle, bus, truck) → unified class `0` = `vehicle`.
- Custom NMS on merged tile predictions.
- **Counts:**
  - `train`: 139 frames, ~2.4k boxes, ~1 empty frame.
  - `eval` (raw teacher output): 245 frames, 71–87 boxes, 186–194 empty frames.
- Backups: `data/labels_auto/` (raw teacher). (`data/labels_v1/`, a pre-correction snapshot, was removed as a duplicate.)

## 4. Manual label audit (done for eval)
- Tooling: `src/edit_labels.py` (scales window→image coords for 4K zoomed display; split is a positional arg and `--empty` an optional flag, so order no longer matters; LMB draws a new box or drags an existing one to move it, RMB removes the selected box — or the last one if nothing is selected — `s` save, `n/d` next, `p/a` prev, `q` quit). `src/preview_labels.py` draws boxes and saves previews to `outputs/preview/`.
- Auto-labeling writes to `data/labels_auto/`; the reviewed dataset in `data/labels/` is never overwritten by a re-run of `src/auto_label.py`.
- **Eval audit:** empty frames `194 → 149` (labeled `51 → 96`), ~45 frames corrected, ~60 boxes added/adjusted, ~5–10 FPs removed.
- **Train labels:** geometric audit of all 139 frames (see §7); 64 oversized teacher boxes removed, `2515 → 2451`. A full frame-by-frame read (smaller noise) is still not done.

## 5. Observations from spot-checks
- **Good:** main cars/vans detected accurately; some two-wheelers captured.
- **Issues:** false positives on road infrastructure (red-and-white barriers, guardrails); part of dense motorcycle clusters near intersections missed; tiny distant vehicles (<20 px) often missed.

## 6. Plan — remaining work
Status: detector built and trained end-to-end; accuracy is currently poor — the model does not generalize even to a held-out train clip, let alone the `eval` split (see §7).

### 6.1 Detector architecture (`src/aerial_vehicle_detector/model.py`) — <500k params (Rule 5) — DONE
- Custom fully-convolutional CNN (not a YOLO variant): depthwise-separable backbone (`DSConv`), single stride-8 scale, `1×1` head → `[obj_logit, cx, cy, w, h]`, one class.
- Output grid is derived from the input (`img_size // 8`); the earlier fixed `grid_size=16` + bilinear downsample was removed because it discarded the model's own `64×64` feature map.
- `base_ch=64` → **207,685 params** (`count_parameters`). Ceiling option: `base_ch=96` → `455,909` (still < 500k).
- Shared helpers now live in the package so both `src/train.py` and eval scripts import them: `build_model`, `count_parameters`, `decode_predictions`, `load_checkpoint`, `OUTPUT_STRIDE`. No more `PYTHONPATH=src` hack.

### 6.2 Training pipeline (`src/train.py`) — WORKING, GENERALIZATION-LIMITED
- Implemented: train-only dataset (`data/frames/train` + `data/labels/train`), validation by **held-out whole clip** (`--val-clip`; `auto` picks the clip closest to `--val-split`, currently `8457857` = 26 of 139 frames), anchor estimated from the training clips only, BCE (objectness) + smooth-L1 on cell-relative centre offsets and anchor-relative log sizes, AdamW with a cosine LR schedule, best-checkpoint save on `val_loss`. `eval` is never touched (Rule 1).
- Runs so far, all `--img-size 1024 --batch-size 2` with clip `8457857` held out: `outputs/checkpoints_clipval_1024` (before the label audit, epoch 2), `outputs/checkpoints_clipval_clean_1024` (after it, epoch 2) and `outputs/checkpoints_aug_1024` (with augmentation, epoch 5).
- Augmentation, cosine LR and early stopping are implemented: random scale/crop (`CROP_SCALE_RANGE = 0.6–1.0`, up to `1.7×` magnification), H/V flips, mild brightness/contrast jitter; `CosineAnnealingLR` with `eta_min = lr · 0.05`; `--patience` (default 8) and `--no-augment` flags. Validation uses its own non-augmented dataset view.
- Results on the held-out clip `8457857` at conf `0.25`: no augmentation `mAP@0.5 = 0.0752`, 0 TP → with augmentation **`0.1714`**, 2 TP (0–200 m) + 3 TP (200–400 m). Train loss now only reaches `4.36` instead of `0.57`, so memorization is gone.
- In-domain control on training clip `3405804` (conf `0.25`): 45 TP at 0–200 m (precision 0.62), `mAP@0.5 = 0.5149`. Unseen-clip `0.17` vs in-domain `0.51` ⇒ scene/scale diversity is the bottleneck, not model capacity.
- Still to do:
  - Add train footage matching the `eval` regime (vertical, large objects) — see §7 scale-gap numbers.
  - Optional: stronger crops, larger `--patience`, CIoU/DFL box losses, letterbox instead of square stretch.
  - Note: a fixed `grid_size` means two objects whose centres fall in one cell collide and one label is dropped silently; at `128×128` this is rare but worth counting.

### 6.3 Evaluation (`src/evaluate.py`)
- Inference on all 245 `eval` frames.
- Match preds↔GT by IoU ≥ 0.5, one-to-one, highest-conf first → TP, FP, FN.
- Assign each box to `0–200 m` / `200–400 m` via the distance estimate.
- Per band: `Detection rate = TP/(TP+FN)`, `Precision = TP/(TP+FP)`, `False alarms/min = FP·60/245`, `Time to first detection` (seconds from clip start), `mAP@0.5` (bonus).

### 6.4 Deliverables
- Sample eval frames (GT green + predictions red) → `outputs/eval_vis_final/` (`--save-vis`).
- Demo video (`src/render_video.py`, runs the detector over a raw clip at native fps) → `outputs/demo/demo_3405804.mp4` (train clip `3405804`; the `eval` clip yields 0 detections, see §7).
- Final eval on all 245 `eval` frames with `outputs/checkpoints_aug_1024/best_model.pt`: `mAP@0.5 = 0.0011`, `0` TP in both bands (0–200 m: 203 FN / 113 FP; 200–400 m: 67 FN / 58 FP). Expected given the scale gap (§7).
- Weights `.pt`: `outputs/checkpoints_aug_1024/best_model.pt` (207,685 params).

### 6.5 Housekeeping
- [x] Removed `edit_labels_v2.py` (superseded by `edit_labels.py`, which has correct coordinate scaling).
- [x] Removed dead template `main.py`, empty `requirements.txt` and the unused `aerial_vehicle_detector:main` entry point in `pyproject.toml`. The `src/aerial_vehicle_detector/` package is now used again — it holds the shared model and decoding helpers.
- Wrap `preview_labels.py` in `if __name__ == "__main__"`.
- [x] Geometric audit of `train` labels done (§7): 64 oversized teacher boxes removed; full frame-by-frame read still open.

## 7. Train-label audit & clean retrain (done)
- Automated geometric sweep over all 139 `train` frames — box height, aspect ratio, frame-relative area, near-duplicate pairs, out-of-frame boxes → 238 raw flags. The meaningful subset: **64 boxes in 30 frames** with `h ≥ 0.12` or area `≥ 3%` of the frame (largest: `w=0.205`, `h=0.446`, i.e. half the frame height).
- All 64 traced back to the teacher output (`data/labels_auto/`), i.e. auto-label false positives that survived the earlier review: 54 in `8457857`, 10 in `3405804` (one tracked object over `f000160…f000360`).
- Removed all 64 after visual confirmation on the overlays (`outputs/train_label_audit/large_boxes/`, full clip in `outputs/train_label_audit/8457857_full/`). `train` boxes **2515 → 2451**; pre-audit copy in `data/labels/train_backup/`. `eval` labels untouched — the `h ≈ 0.11–0.14` boxes there are normal for the vertical `13722965` clip.
- Retrained with the same recipe: `outputs/checkpoints_clipval_clean_1024/best_model.pt` (epoch 2). Held-out clip `8457857` at conf `0.25`: `0/443` GT matched at 0–200 m, `0/157` at 200–400 m, 1 FP, `mAP@0.5 = 0.0752`. **Cleaning the labels did not fix generalization.**
- Root cause found — scale/framing mismatch. Median normalized GT box height per clip (after the audit):

| Clip | Split | Resolution | Frames | Boxes | Median `h` | p95 `h` |
|---|---|---:|---:|---:|---:|---:|
| `3405804` | train | 3840×2160 | 37 | 1303 | 0.029 | 0.066 |
| `5382494` | train | 3840×2160 | 47 | 253 | 0.015 | 0.037 |
| `8457857` | train | 3840×2160 | 26 | 604 | 0.028 | 0.094 |
| `8968356` | train | 1920×1080 | 29 | 291 | 0.008 | 0.012 |
| `13722965` | **eval** | 2160×3840 | 153 | 145 | **0.110** | 0.141 |
| `5200370` | **eval** | 3840×2160 | 92 | 133 | 0.017 | 0.041 |

The typical object in eval `13722965` is ~3.5× larger than in the largest train clip and ~15× larger than in `8968356`, and it is vertical (`2160×3840`) while all four train clips are horizontal.

## 8. Rule compliance checklist
- [x] Rule 1 — eval kept out of labeling/training decisions (used only for final measurement).
- [x] Rule 2 — labels come from `yolo11l`, then manually corrected; counts reported.
- [x] Rule 3 — no aerial datasets used; only COCO-pretrained teacher.
- [x] Rule 4 — both distance bands have data (added `5200370` to eval).
- [x] Rule 5 — detector built at **207,685 params** (`base_ch=64`), verified with `count_parameters`; < 500k.
- [x] Rule 6 — README ≤4 pages with the required sections.
