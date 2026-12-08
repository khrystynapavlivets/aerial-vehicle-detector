"""Render a demo video with detector predictions overlaid on a raw clip."""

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


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the detector over a raw video and write an annotated demo."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/checkpoints_aug_1024/best_model.pt"),
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/raw_videos/3405804-uhd_3840_2160_30fps.mp4"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/demo/demo_3405804.mp4")
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300,
        help="Stop after this many frames; 0 processes the whole clip.",
    )
    parser.add_argument(
        "--out-width",
        type=int,
        default=1920,
        help="Downscale the output to this width (keeps 4K inference but a small file).",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.video.is_file():
        raise FileNotFoundError(f"Video not found: {args.video}")

    device = choose_device()
    model, meta = load_checkpoint(args.checkpoint, map_location=device)
    model = model.to(device)
    img_size = int(meta.get("img_size", 512))
    box_encoding = meta.get("box_encoding", LEGACY_BOX_ENCODING)
    anchor_size = tuple(
        float(value) for value in meta.get("anchor_size", DEFAULT_ANCHOR_SIZE)
    )

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    out_width = min(args.out_width, frame_width)
    out_height = round(frame_height * out_width / frame_width)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for fourcc in ("avc1", "mp4v"):  # prefer H.264 for a small file
        candidate = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*fourcc),
            source_fps,
            (out_width, out_height),
        )
        if candidate.isOpened():
            writer = candidate
            break
    if writer is None:
        raise RuntimeError(f"Failed to open video writer for: {args.output}")

    frame_limit = args.max_frames if args.max_frames > 0 else total_frames
    print(
        f"Checkpoint: {args.checkpoint} | device: {device} | img_size: {img_size} | "
        f"box encoding: {box_encoding}"
    )
    print(
        f"Video: {args.video} | {frame_width}x{frame_height} @ {source_fps:.1f} fps | "
        f"rendering up to {frame_limit} frames -> {args.output} ({out_width}x{out_height})"
    )

    frame_index = 0
    total_boxes = 0
    while frame_index < frame_limit:
        ok, frame = capture.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

        with torch.inference_mode():
            raw = model(tensor.to(device))
            detections = decode_predictions(
                raw,
                conf_thres=args.conf,
                iou_thres=args.iou,
                box_encoding=box_encoding,
                anchor_size=anchor_size,
            )[0].cpu()

        for x1, y1, x2, y2, score in detections:
            point_a = (int(float(x1) * frame_width), int(float(y1) * frame_height))
            point_b = (int(float(x2) * frame_width), int(float(y2) * frame_height))
            cv2.rectangle(frame, point_a, point_b, (0, 255, 0), 3)
            cv2.putText(
                frame,
                f"{float(score):.2f}",
                (point_a[0], max(20, point_a[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        total_boxes += int(detections.shape[0])

        if out_width != frame_width:
            frame = cv2.resize(
                frame, (out_width, out_height), interpolation=cv2.INTER_AREA
            )
        writer.write(frame)
        frame_index += 1

        if frame_index % 50 == 0:
            print(f"  frame {frame_index}/{frame_limit} | boxes so far: {total_boxes}")

    capture.release()
    writer.release()
    print(
        f"Done: {frame_index} frames rendered, {total_boxes} boxes drawn -> {args.output}"
    )


if __name__ == "__main__":
    main()
