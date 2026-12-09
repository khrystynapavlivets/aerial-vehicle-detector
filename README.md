# Aerial Vehicle Detector

> Single-class (`vehicle`) detector for drone footage — a custom fully-convolutional CNN with **207,685 parameters** (< 500k). Trained on four Pexels clips, tested on two held-out clips.

---

## Quick start
The repository includes the trained weights and the pre-rendered results, so the pipeline can be inspected without downloading the source clips. The only prerequisite is [`uv`](https://docs.astral.sh/uv/), which installs Python 3.14 and all dependencies.

```bash
git clone https://github.com/khrystynapavlivets/aerial-vehicle-detector.git
cd aerial-vehicle-detector
uv sync
```

| Look at | What it shows |
|---|---|
| [demo_train_3405804.mp4](deliverables/demo_train_3405804.mp4) | train clip — the detector finds vehicles |
| [demo_eval_13722965.mp4](deliverables/demo_eval_13722965.mp4) | eval clip, rendered as asked — near-empty (see *Results*) |
| [`deliverables/eval_frames/`](deliverables/eval_frames) | 4 eval frames: predictions red, ground truth green |
| [`deliverables/best_model.pt`](deliverables/best_model.pt) | final weights |

Check the parameter budget (no data needed):

```bash
uv run python -c "from aerial_vehicle_detector.model import build_model, count_parameters; print(count_parameters(build_model()))"
# -> (207685, 207685)
```

---

## Reproduce the metrics
Download the **two `eval` clips** via the *Data* links, save them in `data/raw_videos/` under the exact filenames below, then:

```bash
mkdir -p data/raw_videos
uv run python src/extract_frames.py
uv run python src/evaluate.py --checkpoint deliverables/best_model.pt --save-vis --out-dir outputs/eval_vis
```

Retrain from scratch — download the **four `train` clips** (same links), save them in `data/raw_videos/`, then:

```bash
mkdir -p data/raw_videos
uv run python src/extract_frames.py
uv run python src/train.py --img-size 1024 --base-ch 64
```

Render a demo:

```bash
uv run python src/render_video.py --checkpoint deliverables/best_model.pt \
  --video data/raw_videos/3405804-uhd_3840_2160_30fps.mp4 --output outputs/demo/demo.mp4
```

**In the repo:** code, all label sets (`data/labels/`, `data/labels_auto/`), and the deliverables above.
**Not in the repo (large, git-ignored):** raw `*.mp4` clips and extracted `data/frames/` — they are royalty-free Pexels videos, so download them via the *Data* links.

Exact filenames for `data/raw_videos/` (any resolution works — the scripts match on names):
`8968356-hd_1920_1080_30fps.mp4`, `5382494-uhd_3840_2160_24fps.mp4`, `3405804-uhd_3840_2160_30fps.mp4`, `8457857-uhd_3840_2160_24fps.mp4`, `13722965_2160_3840_30fps.mp4`, `5200370-uhd_3840_2160_30fps.mp4`.

---

## Data
Royalty-free Pexels clips (the downloaded `.mp4` files are git-ignored — use the links):

| Role | Description | Link | Local id |
|---|---|---|---|
| `train A` | highway interchange | [8968356](https://www.pexels.com/video/8968356) | `8968356` |
| `train B` | rural highway, light traffic | [5382494](https://www.pexels.com/video/5382494) | `5382494` |
| `train C` | simple highway, top-down | [8457857](https://www.pexels.com/video/8457857) | `8457857` |
| `train D` | urban intersection | [3405804](https://www.pexels.com/video/3405804) | `3405804` |
| `eval` (task clip) | aerial view of cars on a city highway | [32179597](https://www.pexels.com/video/32179597) | `13722965` |
| `eval` (added) | high-altitude panoramic highway | [5200370](https://www.pexels.com/video/5200370) | `5200370` |

Neither `eval` clip was used in any training decision; the added one covers the `200–400 m` band (**Rule 4**).

- **Extraction & split** (`src/extract_frames.py`): `TARGET_FPS = 1.5` for `train` → 139 frames; `TARGET_FPS = 5.0` for `eval` → 245 frames (153 + 92). The `eval` split stays separate from every training decision.
- **Distance estimate** (post-training only, for banding): `d = f · L / h_pixels` with `f = (H / 2) / tan(FOV_v / 2)`, `L ≈ 4.3 m`, `FOV_v ≈ 60°`, `h_pixels` = box height. Rough on purpose — ignores orientation, altitude and lens distortion; used only for banding.

## Labels
- **Auto-labeling (Rule 2):** COCO-pretrained `yolo11l.pt` teacher (`src/auto_label.py`) with overlapping `2×3` tiling (`TILE_OVERLAP = 0.20`, `IMG_SIZE = 1536`); COCO classes `car, motorcycle, bus, truck` → one class `0` = `vehicle`. Raw output kept in `data/labels_auto/`.
  - `train`: 139 frames, ~2.4k boxes, ~1 empty.
  - `eval` (raw): 245 frames, 71–87 boxes, 186–194 empty.
- **Manual review (Rule 2):** custom OpenCV tool `src/edit_labels.py` (+ `src/preview_labels.py`).
  - `eval`, frame-by-frame: recovered missed vehicles, removed false positives → empty frames `194 → 149`, ~45 frames fixed, ~60 boxes added.
  - `train`: geometric sweep of all 139 frames → **64 oversized boxes removed** (54 in `8457857`, 10 in `3405804`), `2515 → 2451`; backup in `data/labels/train_backup/`. Smaller noise still needs a full frame-by-frame read.
- **Rule 3:** no ready-made aerial datasets (VisDrone / AU-AIR / UAVDT) were used.

## Training
- **Detector (Rule 5):** custom fully-convolutional CNN (not a YOLO variant) — depthwise-separable backbone, one stride-8 scale, `1×1` head → `[obj, cx, cy, w, h]`; grid = `img_size / 8`. **`base_ch=64` → 207,685 params** (under 500k); `base_ch=96` → 455,909.
- **Loss / optimizer:** BCE objectness + smooth-L1 center offsets and anchor-relative log sizes; AdamW with cosine LR (`eta_min = lr · 0.05`); early stopping `--patience 8`.
- **Augmentation** (`--no-augment` disables): scale/crop `0.6–1.0` (up to `1.7×`), flips, brightness/contrast. Validation is never augmented.
- **Rule 1 — decisions on train data only:** trains on `data/{frames,labels}/train`; validation holds out one full clip (`8457857`, 26 / 139 frames); anchors come from the other clips. `eval` is never used for training, checkpoint selection or thresholding.

## Eval setup
```bash
uv run python src/evaluate.py --checkpoint deliverables/best_model.pt --save-vis --out-dir outputs/eval_vis
```
Defaults: confidence `0.25`, NMS IoU `0.45`, match IoU `0.5`.
- Metrics per band (`0–200 m`, `200–400 m`): detection rate `TP/(TP+FN)`, precision `TP/(TP+FP)`, false alarms/min (brief formula `FP·60/N_frames` with `N_frames = 245`, plus a 5 fps time-adjusted rate), time-to-first-detection, and bonus `mAP@0.5` (101-point).
- Matching: IoU ≥ 0.5, one-to-one, highest-confidence first; each box is banded by its estimated distance.

## Results
`deliverables/best_model.pt` (= `outputs/checkpoints_aug_1024/best_model.pt`, epoch 5, `img_size=1024`, `cell_anchor_v1`), over all 245 `eval` frames at confidence `0.25`.

| Metric | 0–200 m | 200–400 m |
|---|---:|---:|
| Detection rate | 0.000 (0/203) | 0.000 (0/67) |
| Precision | 0.000 (0/113) | 0.000 (0/58) |
| False alarms/min (brief) | 27.67 | 14.20 |
| False alarms/min (5 fps) | 138.37 | 71.02 |
| Time to first correct detection | none | none |

- `mAP@0.5` (both bands): `0.0011`; **no correct detection matched at IoU 0.5** on `eval`.
- An honest negative result, not a training failure: the same checkpoint scores `0.1714` on a held-out *train* clip and `0.5149` in-domain.
- Cause — a framing/scale gap: eval objects have median normalized height `0.110` in a vertical `2160×3840` frame vs `0.008–0.029` in `16:9` train clips (~3.5–15× smaller).
- Per-clip table and experiment history: `experiments/notes.md`.

## What next
- **Deliberately not pursued:** multi-class detection (a single `vehicle` class is required by the task), cross-frame tracking, synthetic data, fine-tuning the labeling teacher, and exact distance calibration (banding only).
- **Known limitation:** the train-label audit covered geometry only (box size, aspect ratio, duplicates, frame bounds); a full frame-by-frame read for smaller noise was not performed.
- **AI usage:** partial code and documentation were produced with AI assistance; all data, labeling decisions and metric definitions were manually verified.
