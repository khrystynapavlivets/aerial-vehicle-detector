import argparse
from dataclasses import dataclass
from pathlib import Path
import cv2

FRAMES_ROOT = Path("data/frames")
LABELS_ROOT = Path("data/labels")


@dataclass
class UiState:
    """Transient mouse/drawing state for the frame currently on screen."""

    drawing: bool = False
    moving: bool = False
    selected: int = -1
    start: tuple[float, float] = (0.0, 0.0)
    curr: tuple[float, float] = (0.0, 0.0)
    grab: tuple[float, float] = (0.0, 0.0)
    move_orig: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def load_boxes(txt_path: Path, w: int, h: int) -> list[list[float]]:
    if not txt_path.exists():
        return []
    boxes: list[list[float]] = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw / 2.0) * w
        y1 = (yc - bh / 2.0) * h
        x2 = (xc + bw / 2.0) * w
        y2 = (yc + bh / 2.0) * h
        boxes.append([cls_id, x1, y1, x2, y2])
    return boxes


def save_boxes(txt_path: Path, boxes: list[list[float]], w: int, h: int) -> None:
    lines: list[str] = []
    for cls_id, x1, y1, x2, y2 in boxes:
        x1c = max(0.0, min(float(w), min(x1, x2)))
        y1c = max(0.0, min(float(h), min(y1, y2)))
        x2c = max(0.0, min(float(w), max(x1, x2)))
        y2c = max(0.0, min(float(h), max(y1, y2)))
        if (x2c - x1c) <= 1.0 or (y2c - y1c) <= 1.0:
            continue
        xc = ((x1c + x2c) / 2.0) / w
        yc = ((y1c + y2c) / 2.0) / h
        bw = (x2c - x1c) / w
        bh = (y2c - y1c) / h
        lines.append(f"{int(cls_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def win_to_img_coords(
    wx: int, wy: int, win_name: str, img_w: int, img_h: int
) -> tuple[float, float]:
    _, _, win_w, win_h = cv2.getWindowImageRect(win_name)
    if win_w <= 0 or win_h <= 0:
        return float(wx), float(wy)
    ix = wx * (img_w / float(win_w))
    iy = wy * (img_h / float(win_h))
    ix = max(0.0, min(float(img_w), ix))
    iy = max(0.0, min(float(img_h), iy))
    return ix, iy


def find_box_at(px: float, py: float, boxes: list[list[float]]) -> int:
    """Return the index of the topmost box containing (px, py), or -1."""
    for i in range(len(boxes) - 1, -1, -1):
        _, x1, y1, x2, y2 = boxes[i]
        if min(x1, x2) <= px <= max(x1, x2) and min(y1, y2) <= py <= max(y1, y2):
            return i
    return -1


def clamp_box(box: list[float], w: int, h: int) -> list[float]:
    cls_id, x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(w), x1))
    y1 = max(0.0, min(float(h), y1))
    x2 = max(0.0, min(float(w), x2))
    y2 = max(0.0, min(float(h), y2))
    return [cls_id, x1, y1, x2, y2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive editor for YOLO label files."
    )
    parser.add_argument(
        "split",
        nargs="?",
        default="eval",
        help="Frame split to review (default: eval).",
    )
    parser.add_argument(
        "--empty",
        action="store_true",
        help="Review only frames without any labelled boxes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = args.split
    only_empty = args.empty

    img_dir = FRAMES_ROOT / split
    lbl_dir = LABELS_ROOT / split
    lbl_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if only_empty:
        images = [
            p
            for p in images
            if not (lbl_dir / f"{p.stem}.txt").exists()
            or not (lbl_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip()
        ]

    if not images:
        print(f"Немає кадрів для перегляду у '{split}'.")
        return

    idx = 0
    state = UiState()

    while 0 <= idx < len(images):
        img_path = images[idx]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        orig = cv2.imread(str(img_path))
        if orig is None:
            idx += 1
            continue

        h, w = orig.shape[:2]
        boxes = load_boxes(lbl_path, w, h)
        modified = False
        state.drawing = False
        state.moving = False
        state.selected = -1

        win_name = f"Edit [{split}] ({idx + 1}/{len(images)}): {img_path.name}"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)

        def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
            nonlocal boxes, modified
            ix, iy = win_to_img_coords(x, y, win_name, w, h)

            if event == cv2.EVENT_LBUTTONDOWN:
                hit = find_box_at(ix, iy, boxes)
                if hit >= 0:
                    # Grab an existing box to move it.
                    state.selected = hit
                    state.moving = True
                    state.grab = (ix, iy)
                    _, x1, y1, x2, y2 = boxes[hit]
                    state.move_orig = (x1, y1, x2, y2)
                else:
                    # Start drawing a new box on empty space.
                    state.selected = -1
                    state.drawing = True
                    state.start = (ix, iy)
                    state.curr = (ix, iy)
            elif event == cv2.EVENT_MOUSEMOVE:
                if state.drawing:
                    state.curr = (ix, iy)
                elif state.moving and state.selected >= 0:
                    dx = ix - state.grab[0]
                    dy = iy - state.grab[1]
                    x1, y1, x2, y2 = state.move_orig
                    boxes[state.selected] = [
                        boxes[state.selected][0],
                        x1 + dx,
                        y1 + dy,
                        x2 + dx,
                        y2 + dy,
                    ]
                    modified = True
            elif event == cv2.EVENT_LBUTTONUP:
                if state.drawing:
                    state.drawing = False
                    state.curr = (ix, iy)
                    x1 = min(state.start[0], state.curr[0])
                    y1 = min(state.start[1], state.curr[1])
                    x2 = max(state.start[0], state.curr[0])
                    y2 = max(state.start[1], state.curr[1])
                    if (x2 - x1) > 4.0 and (y2 - y1) > 4.0:
                        boxes.append([0, x1, y1, x2, y2])
                        state.selected = len(boxes) - 1
                        modified = True
                elif state.moving and state.selected >= 0:
                    state.moving = False
                    boxes[state.selected] = clamp_box(boxes[state.selected], w, h)
                    modified = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                if state.selected >= 0:
                    boxes.pop(state.selected)
                    state.selected = -1
                    modified = True
                elif boxes:
                    boxes.pop()
                    modified = True

        cv2.setMouseCallback(win_name, on_mouse)

        while True:
            vis = orig.copy()
            for i, (_, x1, y1, x2, y2) in enumerate(boxes):
                color = (0, 165, 255) if i == state.selected else (0, 255, 0)
                thickness = 4 if i == state.selected else 3
                cv2.rectangle(
                    vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness
                )
            if state.drawing:
                cv2.rectangle(
                    vis,
                    (int(state.start[0]), int(state.start[1])),
                    (int(state.curr[0]), int(state.curr[1])),
                    (0, 255, 255),
                    3,
                )

            cv2.putText(
                vis,
                f"Boxes: {len(boxes)} | LMB: +box / drag box | RMB: -box | d/n: next | a/p: prev | s: save | q: quit",
                (24, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
            )
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(30) & 0xFF

            if key == ord("s"):
                save_boxes(lbl_path, boxes, w, h)
                modified = False
                print(f"Збережено {lbl_path} ({len(boxes)} боксів)")
            elif key in (ord("n"), ord("d")):
                if modified:
                    save_boxes(lbl_path, boxes, w, h)
                idx += 1
                break
            elif key in (ord("p"), ord("a")):
                if modified:
                    save_boxes(lbl_path, boxes, w, h)
                idx = max(0, idx - 1)
                break
            elif key == ord("q"):
                if modified:
                    save_boxes(lbl_path, boxes, w, h)
                cv2.destroyAllWindows()
                return

        cv2.destroyWindow(win_name)


if __name__ == "__main__":
    main()
