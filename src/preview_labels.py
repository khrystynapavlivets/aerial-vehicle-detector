from pathlib import Path
import cv2

FRAMES_DIR = Path("data/frames/train")
LABELS_DIR = Path("data/labels/train")
OUT_DIR = Path("outputs/preview")
LIMIT = 15

OUT_DIR.mkdir(parents=True, exist_ok=True)

images = sorted(
    [p for p in FRAMES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
)[:LIMIT]

for img_path in images:
    img = cv2.imread(str(img_path))
    if img is None:
        continue

    h, w = img.shape[:2]
    label_path = LABELS_DIR / f"{img_path.stem}.txt"
    boxes_count = 0

    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = parts[0]
            xc, yc, bw, bh = map(float, parts[1:5])

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                cls_id,
                (x1, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
            boxes_count += 1

    out_name = f"{img_path.stem}_boxes_{boxes_count}{img_path.suffix}"
    cv2.imwrite(str(OUT_DIR / out_name), img)

print(f"Готово! Збережено {len(images)} зображень у {OUT_DIR}")
