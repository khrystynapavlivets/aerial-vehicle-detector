from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

from aerial_vehicle_detector.model import (
    DEFAULT_ANCHOR_SIZE,
    LEGACY_BOX_ENCODING,
    decode_predictions,
    load_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference preview on images")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/checkpoints/best_model.pt")
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/frames/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/preview"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, meta = load_checkpoint(args.checkpoint, map_location=device)
    model.to(device)

    img_size = int(meta.get("img_size", 512))
    box_encoding = meta.get("box_encoding", LEGACY_BOX_ENCODING)
    anchor_size = tuple(
        float(value) for value in meta.get("anchor_size", DEFAULT_ANCHOR_SIZE)
    )
    exts = {".jpg", ".jpeg", ".png"}
    images = sorted([p for p in args.input_dir.iterdir() if p.suffix.lower() in exts])[
        : args.limit
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

        with torch.no_grad():
            pred = model(tensor.to(device))
            dets = decode_predictions(
                pred,
                conf_thres=args.conf,
                iou_thres=args.iou,
                box_encoding=box_encoding,
                anchor_size=anchor_size,
            )[0].cpu()

        vis = bgr.copy()
        for x1, y1, x2, y2, score in dets:
            px1 = int(float(x1) * w)
            py1 = int(float(y1) * h)
            px2 = int(float(x2) * w)
            py2 = int(float(y2) * h)
            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"{float(score):.2f}",
                (px1, max(15, py1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        out_path = args.output_dir / img_path.name
        cv2.imwrite(str(out_path), vis)
        print(f"{img_path.name}: {len(dets)} boxes -> {out_path}")


if __name__ == "__main__":
    main()
