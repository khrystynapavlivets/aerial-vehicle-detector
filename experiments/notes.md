## Notes on Data Preparation and Auto-Labeling (`aerial-vehicle-detector`)

### Configuration and Environment
* Dependencies and the environment are managed via `uv` (`pyproject.toml`, `uv.lock`, `.venv`), and `ruff` is used for code formatting (`uv run ruff format .`).
* `src/auto_label.py` uses tiling for 4K frames (`3840x2160`) (`USE_TILES = True`, `TILE_ROWS = 2`, `TILE_COLS = 3` with `TILE_OVERLAP`) along with a high `IMG_SIZE = 1536` to help detect small objects in aerial footage.
* All vehicle classes from `VEHICLE_CLASS_IDS = {2, 3, 5, 7}` are mapped into a single unified class `0` (`vehicle`) in YOLO format (`class x_center y_center width height`).

### Auto-Labeling and Visual Audit Results (`train`)
* An earlier check on the `train` split (139 images) recorded `2516` boxes and `3` empty frames; after re-running `src/auto_label.py` (`yolo11l.pt`), `train` had `2407` boxes and `1` empty frame, while `eval` (245 images) had `87` boxes and `186` empty frames.
* Visual inspection of frames (including `3405804_f000000`) showed:
  * **What works well:** main cars and the van are detected accurately, and some smaller two-wheeled vehicles are also captured.
  * **Common issues:** false positives appear on road infrastructure (such as the red-and-white barrier/guardrail), and part of the dense cluster of motorcycles/scooters near the intersection is missed.
* For quick visual checks, the temporary `src/preview_labels.py` script draws boxes onto frames and saves previews to `outputs/preview/`.

### Next Steps
* Inspect empty frames and frames with the highest box counts to estimate the share of false positives and missed detections.
* Adjust `CONF_THRESHOLD`, `IOU_THRESHOLD`, or tiling settings in `src/auto_label.py` if needed before training (`src/train.py`).
* Keep backup copies of labels (for example, in `data/labels_v1`) before re-running auto-labeling.