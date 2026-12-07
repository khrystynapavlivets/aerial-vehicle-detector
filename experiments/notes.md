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
- Backups: `data/labels_auto/` (raw teacher), `data/labels_v1/` (snapshot before corrections).

## 4. Manual label audit (done for eval)
- Tooling: `src/edit_labels.py` (scales window→image coords for 4K zoomed display; split is a positional arg and `--empty` an optional flag, so order no longer matters; LMB draws a new box or drags an existing one to move it, RMB removes the selected box — or the last one if nothing is selected — `s` save, `n/d` next, `p/a` prev, `q` quit). `src/preview_labels.py` draws boxes and saves previews to `outputs/preview/`.
- Auto-labeling writes to `data/labels_auto/`; the reviewed dataset in `data/labels/` is never overwritten by a re-run of `src/auto_label.py`.
- **Eval audit:** empty frames `194 → 149` (labeled `51 → 96`), ~45 frames corrected, ~60 boxes added/adjusted, ~5–10 FPs removed.
- **Train labels:** only spot-checked on high-box-count and empty frames; no full sweep yet.

## 5. Observations from spot-checks
- **Good:** main cars/vans detected accurately; some two-wheelers captured.
- **Issues:** false positives on road infrastructure (red-and-white barriers, guardrails); part of dense motorcycle clusters near intersections missed; tiny distant vehicles (<20 px) often missed.

## 6. Plan — remaining work
Status: detector built and `src/train.py` works end-to-end; training itself not run yet.

### 6.1 Detector architecture (`src/aerial_vehicle_detector/model.py`) — <500k params (Rule 5) — DONE
- Custom fully-convolutional CNN (not a YOLO variant): depthwise-separable backbone (`DSConv`), single stride-8 scale, `1×1` head → `[obj_logit, cx, cy, w, h]`, one class.
- Output grid is derived from the input (`img_size // 8`); the earlier fixed `grid_size=16` + bilinear downsample was removed because it discarded the model's own `64×64` feature map.
- `base_ch=64` → **207,685 params** (`count_parameters`). Ceiling option: `base_ch=96` → `455,909` (still < 500k).
- Shared helpers now live in the package so both `src/train.py` and eval scripts import them: `build_model`, `count_parameters`, `decode_predictions`, `load_checkpoint`, `OUTPUT_STRIDE`. No more `PYTHONPATH=src` hack.

### 6.2 Training pipeline (`src/train.py`) — PARTIAL
- Implemented: train-only dataset (`data/frames/train` + `data/labels/train`), random `--val-split 0.15`, BCE (objectness) + smooth-L1 (box), AdamW (constant LR), best-checkpoint save on `val_loss`. `eval` is never touched (Rule 1).
- Still to do:
  - Split the validation set **by clip** instead of randomly (currently near-duplicate frames can leak between train and val and make `val_loss` optimistic).
  - Losses: README was rewritten to describe the implemented recipe (BCE + smooth-L1); upgrading to CIoU/DFL is optional.
  - Add augmentations (H/V flips, mild color jitter) and a cosine LR schedule.
  - Note: a fixed `grid_size` means two objects whose centers fall in one cell collide and one label is dropped silently; at `64×64` this is rare but worth counting.
  - Frame resize is a plain square `cv2.resize` (no letterbox), so the 16:9 frame is stretched; consider preserving aspect ratio.

### 6.3 Evaluation (`src/evaluate.py` + `configs/eval_metrics.yaml`)
- Inference on all 245 `eval` frames.
- Match preds↔GT by IoU ≥ 0.5, one-to-one, highest-conf first → TP, FP, FN.
- Assign each box to `0–200 m` / `200–400 m` via the distance estimate.
- Per band: `Detection rate = TP/(TP+FN)`, `Precision = TP/(TP+FP)`, `False alarms/min = FP·60/245`, `Time to first detection` (seconds from clip start), `mAP@0.5` (bonus).

### 6.4 Deliverables
- Sample eval frames: predictions + GT side-by-side → `outputs/`.
- Demo video of the detector on the eval clip.
- Weights `.pt` (small, given <500k params).

### 6.5 Housekeeping
- [x] Removed `edit_labels_v2.py` (superseded by `edit_labels.py`, which has correct coordinate scaling).
- [x] Removed dead template `main.py`, empty `requirements.txt` and the unused `aerial_vehicle_detector:main` entry point in `pyproject.toml`. The `src/aerial_vehicle_detector/` package is now used again — it holds the shared model and decoding helpers.
- Wrap `preview_labels.py` in `if __name__ == "__main__"`.
- Full manual audit of `train` labels to reduce noise.

## 7. Rule compliance checklist
- [x] Rule 1 — eval kept out of labeling/training decisions (used only for final measurement).
- [x] Rule 2 — labels come from `yolo11l`, then manually corrected; counts reported.
- [x] Rule 3 — no aerial datasets used; only COCO-pretrained teacher.
- [x] Rule 4 — both distance bands have data (added `5200370` to eval).
- [x] Rule 5 — detector built at **207,685 params** (`base_ch=64`), verified with `count_parameters`; < 500k.
- [x] Rule 6 — README ≤4 pages with the required sections.
