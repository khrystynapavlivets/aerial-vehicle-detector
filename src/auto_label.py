from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


FRAMES_ROOT = Path("data/frames")
# Raw teacher output goes to a separate directory so it never overwrites the
# reviewed/corrected dataset in `data/labels`.
LABELS_ROOT = Path("data/labels_auto")


TEACHER_MODEL = "yolo11l.pt"
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.18
IMG_SIZE = 1536

USE_TILES = True
TILE_ROWS = 2
TILE_COLS = 3
TILE_OVERLAP = 0.20

VEHICLE_CLASS_IDS = {2, 3, 5, 7}


def box_iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=np.float32)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_a + area_b - inter_area

    return np.where(union > 0, inter_area / union, 0.0)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    if len(boxes) == 0:
        return []

    order = np.argsort(-scores)
    keep: list[int] = []

    while len(order) > 0:
        idx = int(order[0])
        keep.append(idx)
        if len(order) == 1:
            break
        ious = box_iou_xyxy(boxes[idx], boxes[order[1:]])
        order = order[1:][ious < iou_thr]

    return keep


def generate_tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    tiles: list[tuple[int, int, int, int]] = []
    step_w = width / TILE_COLS
    step_h = height / TILE_ROWS
    pad_w = int(step_w * TILE_OVERLAP)
    pad_h = int(step_h * TILE_OVERLAP)

    for r in range(TILE_ROWS):
        for c in range(TILE_COLS):
            x1 = max(0, int(c * step_w) - pad_w)
            y1 = max(0, int(r * step_h) - pad_h)
            x2 = min(width, int((c + 1) * step_w) + pad_w)
            y2 = min(height, int((r + 1) * step_h) + pad_h)
            tiles.append((x1, y1, x2, y2))

    return tiles


def predict_vehicles_xyxy(
    model: YOLO, image: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []

    sources: list[tuple[np.ndarray, int, int]] = [(image, 0, 0)]
    if USE_TILES:
        for x1, y1, x2, y2 in generate_tiles(w, h):
            crop = image[y1:y2, x1:x2]
            if crop.size > 0:
                sources.append((crop, x1, y1))

    for crop, ox, oy in sources:
        res = model.predict(
            source=crop,
            conf=CONF_THRESHOLD,
            imgsz=IMG_SIZE,
            verbose=False,
        )[0]

        if res.boxes is None or len(res.boxes) == 0:
            continue

        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        mask = np.isin(cls_ids, list(VEHICLE_CLASS_IDS))
        if not np.any(mask):
            continue

        xyxy = res.boxes.xyxy.cpu().numpy()[mask].astype(np.float32)
        confs = res.boxes.conf.cpu().numpy()[mask].astype(np.float32)

        xyxy[:, [0, 2]] += ox
        xyxy[:, [1, 3]] += oy

        all_boxes.append(xyxy)
        all_scores.append(confs)

    if not all_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    boxes = np.vstack(all_boxes)
    scores = np.concatenate(all_scores)

    keep_idx = nms_xyxy(boxes, scores, IOU_THRESHOLD)
    return boxes[keep_idx], scores[keep_idx]


def xyxy_to_yolo_norm(boxes: np.ndarray, width: int, height: int) -> list[str]:
    lines: list[str] = []
    for x1, y1, x2, y2 in boxes:
        x1 = float(np.clip(x1, 0, width))
        y1 = float(np.clip(y1, 0, height))
        x2 = float(np.clip(x2, 0, width))
        y2 = float(np.clip(y2, 0, height))

        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw <= 1.0 or bh <= 1.0:
            continue

        xc = ((x1 + x2) / 2.0) / width
        yc = ((y1 + y2) / 2.0) / height
        wn = bw / width
        hn = bh / height

        lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

    return lines


def auto_label_split(split: str, model: YOLO) -> None:
    img_dir = FRAMES_ROOT / split
    lbl_dir = LABELS_ROOT / split
    lbl_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    if not images:
        print(f"[WARN] No images found in {img_dir}")
        return

    total_boxes = 0
    empty_frames = 0

    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        h, w = image.shape[:2]
        boxes, _ = predict_vehicles_xyxy(model, image)
        lines = xyxy_to_yolo_norm(boxes, w, h)

        if not lines:
            empty_frames += 1

        total_boxes += len(lines)
        (lbl_dir / f"{img_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )

    print(
        f"[{split.upper()}] Images: {len(images)} | "
        f"Total 'vehicle' boxes: {total_boxes} | "
        f"Empty frames: {empty_frames}"
    )


def main() -> None:
    model = YOLO(TEACHER_MODEL)
    auto_label_split("train", model)
    auto_label_split("eval", model)


if __name__ == "__main__":
    main()
