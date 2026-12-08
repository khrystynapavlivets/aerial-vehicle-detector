import argparse
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview YOLO labels on train frames")
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames/train"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/preview"))
    parser.add_argument("--clip", type=str, help="Only render a source clip ID")
    parser.add_argument("--limit", type=int, default=15, help="0 renders all frames")
    args = parser.parse_args()

    if not args.frames_dir.is_dir():
        raise FileNotFoundError(f"Frames directory not found: {args.frames_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p
        for p in args.frames_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if args.clip:
        images = [p for p in images if p.stem.startswith(f"{args.clip}_f")]
    if args.limit > 0:
        images = images[: args.limit]

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        label_path = args.labels_dir / f"{img_path.stem}.txt"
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
        cv2.imwrite(str(args.out_dir / out_name), img)

    print(f"Done! Saved {len(images)} images to {args.out_dir}")


if __name__ == "__main__":
    main()
