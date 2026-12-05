from pathlib import Path
import sys
import cv2

FRAMES_ROOT = Path("data/frames")
LABELS_ROOT = Path("data/labels")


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


def main() -> None:
    split = (
        sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "eval"
    )
    only_empty = "--empty" in sys.argv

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
    drawing = False
    start_pt = (0, 0)
    curr_pt = (0, 0)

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

        win_name = f"Edit [{split}] ({idx + 1}/{len(images)}): {img_path.name}"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)

        def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
            nonlocal drawing, start_pt, curr_pt, boxes, modified
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                start_pt = (x, y)
                curr_pt = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and drawing:
                curr_pt = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and drawing:
                drawing = False
                curr_pt = (x, y)
                x1, y1 = min(start_pt[0], curr_pt[0]), min(start_pt[1], curr_pt[1])
                x2, y2 = max(start_pt[0], curr_pt[0]), max(start_pt[1], curr_pt[1])
                if (x2 - x1) > 2 and (y2 - y1) > 2:
                    boxes.append([0, float(x1), float(y1), float(x2), float(y2)])
                    modified = True
            elif event == cv2.EVENT_RBUTTONDOWN and boxes:
                boxes.pop()
                modified = True

        cv2.setMouseCallback(win_name, on_mouse)

        while True:
            vis = orig.copy()
            for _, x1, y1, x2, y2 in boxes:
                cv2.rectangle(
                    vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2
                )
            if drawing:
                cv2.rectangle(vis, start_pt, curr_pt, (0, 255, 255), 2)

            cv2.putText(
                vis,
                f"Boxes: {len(boxes)} | LMB: +box | RMB: -last | d/n: next | a/p: prev | s: save | q: quit",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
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
