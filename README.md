# Aerial Vehicle Detector

Single-class (`vehicle`) detector for drone footage: trained on four Pexels clips, measured on two
held-out clips. A custom fully-convolutional CNN with **207,685 parameters**.

## Reproduce
Needs [`uv`](https://docs.astral.sh/uv/) only — it installs Python 3.14 and every dependency.
```bash
git clone https://github.com/khrystynapavlivets/aerial-vehicle-detector.git
cd aerial-vehicle-detector
uv sync
```
**In the repo:** code, all label sets (`data/labels/`) and the deliverables (`deliverables/best_model.pt`, demo videos, prediction/GT frames) — **no download is needed to view the results**. **Not in the repo (large, git-ignored):** the raw `*.mp4` clips and the extracted `data/frames/`; the clips are royalty-free Pexels videos, so download them yourself from the links in **Data** below.

- **Inspect with no downloads:** `deliverables/` is ready to view. Parameter count:
  `uv run python -c "from aerial_vehicle_detector.model import build_model, count_parameters; print(count_parameters(build_model()))"` → `(207685, 207685)`.
- **Reproduce the eval metrics:** download the two `eval` clips from the **Data** links and save them in `data/raw_videos/` renamed to the exact filenames (last bullet), then:
  ```bash
  mkdir -p data/raw_videos
  uv run python src/extract_frames.py
  uv run python src/evaluate.py --checkpoint deliverables/best_model.pt --save-vis --out-dir outputs/eval_vis
  ```
- **Retrain from scratch:** download the four `train` clips from the same **Data** links, rename them likewise into `data/raw_videos/` (`mkdir -p data/raw_videos`), then `uv run python src/extract_frames.py` and `uv run python src/train.py --img-size 1024 --base-ch 64` (labels are already in `data/labels/train/`).
- **Render a demo:** `uv run python src/render_video.py --checkpoint deliverables/best_model.pt --video data/raw_videos/3405804-uhd_3840_2160_30fps.mp4 --output outputs/demo/demo.mp4`.
- **Exact filenames** to use when saving the downloads in `data/raw_videos/` (any exported resolution is fine — the scripts match on filenames): `8968356-hd_1920_1080_30fps.mp4`, `5382494-uhd_3840_2160_24fps.mp4`, `3405804-uhd_3840_2160_30fps.mp4`, `8457857-uhd_3840_2160_24fps.mp4`, `13722965_2160_3840_30fps.mp4`, `5200370-uhd_3840_2160_30fps.mp4`.

## Data
- **Video sources**:
  - `train A` (highway interchange): [pexels.com/video/8968356](https://www.pexels.com/video/8968356); local id `8968356`.
  - `train B` (rural highway, light traffic): [pexels.com/video/5382494](https://www.pexels.com/video/5382494); local id `5382494`.
  - `train C` (simple highway, top-down): [pexels.com/video/8457857](https://www.pexels.com/video/8457857); local id `8457857`.
  - `train D` (urban intersection): [pexels.com/video/3405804](https://www.pexels.com/video/3405804); local id `3405804`.
  - **`eval` — two held-out clips** (neither used in any training decision):
    - the task's eval clip [pexels.com/video/32179597](https://www.pexels.com/video/32179597) (aerial view of cars on a city highway); local id `13722965`.
    - additionally provided to cover the `200–400 m` band (Rule 4): [pexels.com/video/5200370](https://www.pexels.com/video/5200370) (high-altitude panoramic highway); local id `5200370`.
- **Frame extraction & split** (`src/extract_frames.py`): sampled at `TARGET_FPS = 1.5` for `train` (139 frames) and `TARGET_FPS = 5.0` for `eval` (245 frames: 153 from `13722965` + 92 from `5200370`). The `eval` split is kept strictly separate from any training decision.
- **Distance estimation assumptions** (used only after training to assign detections to the `0–200 m` / `200–400 m` bands):
  - Reference real vehicle length `L ≈ 4.3 m` (typical sedan; vans/SUVs up to ~4.5 m).
  - Assumed vertical `FOV_v ≈ 60°` (drone wide-angle lens): `f = (H / 2) / tan(FOV_v / 2)`, where `H` is the frame's image height.
  - Distance `d = f · L / h_pixels`, where `h_pixels` is the **height** of the bounding box (more stable than width for oblique aerial views). With normalized box height `h_norm` this simplifies to `d = L / (2 · tan(FOV_v / 2) · h_norm)`.
  - Known limitation: rough estimate — ignores vehicle orientation, altitude changes and lens distortion; used only for banding, not for reporting exact ranges.

## Labels
- **Auto-labeling (Rule 2):** generated with a COCO-pretrained `yolo11l.pt` teacher (`src/auto_label.py`) using overlapping tiling (`2×3` tiles, `TILE_OVERLAP = 0.20`, `IMG_SIZE = 1536`) to catch small vehicles in 4K frames. All COCO vehicle classes (`car, motorcycle, bus, truck`) are mapped to a single class `0` = `vehicle`. Raw teacher output is preserved in `data/labels_auto/`.
  - `train`: 139 frames, ~2.4k `vehicle` boxes, ~1 empty frame.
  - `eval` (raw): 245 frames, 71–87 boxes, 186–194 empty frames.
- **Manual review & correction (Rule 2):**
  - Built a custom OpenCV annotation tool (`src/edit_labels.py`, with window-to-image coordinate scaling for zoomed 4K display) and a preview script (`src/preview_labels.py`) to draw and save boxes.
  - `eval`, frame-by-frame: recovered vehicles missed by the teacher (top-down views, distant traffic) and removed false positives on road infrastructure. **Empty frames reduced `194 → 149`** (labelled `51 → 96`); ~45 frames corrected, ~60 boxes added/adjusted, ~5–10 false positives removed.
  - `train`: geometric sweep of all 139 frames (box height, aspect ratio, area, duplicates, frame bounds) plus visual confirmation of every flagged frame. **64 oversized boxes removed from 30 frames** (54 in `8457857`, 10 in `3405804`) — all traced back to the teacher output and sitting on road infrastructure rather than vehicles; `train` boxes **2515 → 2451**. Pre-audit copy in `data/labels/train_backup/`. Smaller noise (misplaced/short boxes) would need a full frame-by-frame read, which has not been done.
- **Rule 3 compliance:** no ready-made aerial datasets (VisDrone, AU-AIR, UAVDT) were used; only COCO-pretrained `yolo11l` as a labeling teacher.

## Training
- **Detector (Rule 5):** a custom, fully-convolutional CNN — not a YOLO variant. A depthwise-separable backbone over a single stride-8 feature scale, then a `1×1` head predicting objectness, cell-relative center offsets, and log width/height relative to a train-only anchor. The output grid follows the input (`img_size / 8`), so the network keeps its native feature resolution.
  - **`base_ch=64` → 207,685 parameters** (verified with `count_parameters`), under `500,000`. `base_ch=96` → `455,909` is the largest variant that still fits.
- **Loss / optimizer:** BCE on objectness plus smooth-L1 on cell-relative center offsets and anchor-relative log sizes at positive cells; AdamW with a cosine LR schedule (`eta_min = lr · 0.05`) and early stopping (`--patience`, default 8).
- **Train-time augmentation** (`--no-augment` disables it): random scale/crop (`CROP_SCALE_RANGE = 0.6–1.0`, i.e. surviving objects are magnified up to `1.7×`), horizontal/vertical flips, and mild brightness/contrast jitter. Validation is never augmented.
- **Rule 1 compliance (decisions on train data only):** trains on `data/frames/train` + `data/labels/train` only; validation holds out one complete source clip (`--val-clip auto` → `8457857`, 26 of 139 frames); anchor sizes are estimated from the remaining training clips only. The `eval` split is reserved for final measurement — never for training, checkpoint selection, or threshold tuning.

## Eval setup
- Run with `uv run python src/evaluate.py --checkpoint deliverables/best_model.pt --save-vis --out-dir outputs/eval_vis_final`. Defaults: confidence threshold `0.25`, NMS IoU `0.45`, matching IoU `0.5`, eval frames/labels under `data/frames/eval` and `data/labels/eval`.
- **Metrics** (computed separately for `0–200 m` and `200–400 m`):
  - `Detection rate = TP / (TP + FN)`, `Precision = TP / (TP + FP)`.
  - The brief's `False alarms / min = FP · 60 / N_frames` is reported literally (`N_frames = 245`); since eval frames are sampled at 5 fps, a time-adjusted rate `FP · 60 / (N_frames / 5)` is also reported.
  - `Time to first detection` in seconds from the start of each eval clip, per band.
  - `mAP@0.5` over both in-range bands (bonus), using 101-point interpolated precision.
- **Matching:** predictions matched to ground truth by IoU ≥ 0.5, one-to-one, highest-confidence first. Each box is assigned to a band by its estimated distance.
- **Deliverables:** weights `deliverables/best_model.pt`; eval frames with predictions (red) and ground truth (green) in `deliverables/eval_frames/`; demo videos `deliverables/demo_train_3405804.mp4` (train clip — the detector finds vehicles) and `deliverables/demo_eval_13722965.mp4` (eval clip `13722965`, rendered as asked; near-empty because of the scale gap in *Results*).

## Results
Final checkpoint: `deliverables/best_model.pt` (= `outputs/checkpoints_aug_1024/best_model.pt`, epoch 5, 207,685 parameters, `img_size=1024`, `cell_anchor_v1`). Evaluated on all 245 held-out `eval` frames at confidence threshold `0.25`.

| Metric | 0–200 m | 200–400 m |
|---|---:|---:|
| Detection rate | 0.000 (0/203) | 0.000 (0/67) |
| Precision | 0.000 (0/113) | 0.000 (0/58) |
| False alarms/min (brief formula) | 27.67 | 14.20 |
| False alarms/min (time-adjusted at 5 fps) | 138.37 | 71.02 |
| Time to first correct detection | none | none |

`mAP@0.5` over both in-range bands: `0.0011` (270 in-range GT boxes; 8 additional GT boxes are estimated beyond 400 m). **No correct detections were matched at IoU `0.5` on `eval`.** This is a clear negative result, not a training failure: the same checkpoint reaches `mAP@0.5 = 0.1714` on a held-out *train* clip and `0.5149` on a *training* clip it has seen. The cause is a framing/scale gap — the typical object in eval clip `13722965` has median normalized height `0.110` and a vertical `2160×3840` framing, versus `0.008–0.029` and horizontal `16:9` across all four train clips (~3.5–15× smaller). Full per-clip table and experiment history are in `experiments/notes.md`. The time-adjusted false-alarm rate is the physically meaningful rate for the 5 fps sampled frames; both rates are shown because the brief specifies the unadjusted formula.

## What next
- **Close the train→eval framing/scale gap (highest-value):** add train footage shot at a comparable altitude/framing to `13722965` (vertical, large objects). Evidence: in-domain `mAP@0.5 = 0.51` vs `0.17` on an unseen train clip — diversity is the bottleneck, not capacity.
- Finish the train-label frame-by-frame read (smaller noise beyond the 64 oversized boxes remains).
- Possible refinements: stronger crops, longer training with a larger `--patience`, CIoU/DFL box losses, letterbox instead of square stretch, and overlapping tiles for far-range recall.
- **Intentionally not done / out of scope:** multi-class detection (single `vehicle` class per the task), cross-frame tracking, synthetic data, fine-tuning the teacher, exact distance calibration (banding only).
- **AI usage:** partial code generation and documentation with AI assistance; all data, labeling decisions, and metric definitions are manually verified.
