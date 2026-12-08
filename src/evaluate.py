"""Evaluate the detector on the held-out eval split."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from aerial_vehicle_detector.model import (
    DEFAULT_ANCHOR_SIZE,
    LEGACY_BOX_ENCODING,
    decode_predictions,
    load_checkpoint,
)

VEHICLE_LENGTH_M = 4.3
VERTICAL_FOV_DEG = 60.0
DISTANCE_BANDS = ((0.0, 200.0), (200.0, 400.0))
BAND_NAMES = ("0-200 m", "200-400 m")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FRAME_NAME_RE = re.compile(r"^(?P<clip>.+)_f(?P<index>\d+)$")


@dataclass
class FrameEvaluation:
    path: Path
    clip: str
    frame_index: int
    ground_truth: np.ndarray
    ground_truth_bands: np.ndarray
    predictions: np.ndarray
    prediction_bands: np.ndarray
    image: np.ndarray | None = None


def parse_frame_name(stem: str) -> tuple[str, int]:
    match = FRAME_NAME_RE.match(stem)
    if match is None:
        raise ValueError(f"Frame name must end with '_f<frame number>', got {stem!r}")
    return match.group("clip"), int(match.group("index"))


def estimate_distance_m(normalized_height: float) -> float:
    """Estimate distance from normalized box height using the README assumptions."""
    if normalized_height <= 0:
        return math.inf
    focal_over_height = 1.0 / (2.0 * math.tan(math.radians(VERTICAL_FOV_DEG) / 2.0))
    return VEHICLE_LENGTH_M * focal_over_height / normalized_height


def get_distance_band(normalized_height: float) -> int:
    distance = estimate_distance_m(normalized_height)
    for band_index, (lower, upper) in enumerate(DISTANCE_BANDS):
        if lower <= distance < upper:
            return band_index
    return -1


def load_ground_truth(label_path: Path) -> np.ndarray:
    """Load YOLO labels as normalized xyxy boxes."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing eval label file: {label_path}")

    boxes: list[list[float]] = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            raise ValueError(f"Invalid label at {label_path}:{line_number}")

        _, center_x, center_y, width, height = map(float, parts[:5])
        if width <= 0 or height <= 0:
            continue

        x1 = max(0.0, center_x - width / 2.0)
        y1 = max(0.0, center_y - height / 2.0)
        x2 = min(1.0, center_x + width / 2.0)
        y2 = min(1.0, center_y + height / 2.0)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])

    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if not len(boxes_a) or not len(boxes_b):
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0.0, None).prod(axis=2)
    area_a = np.clip(boxes_a[:, 2:] - boxes_a[:, :2], 0.0, None).prod(axis=1)
    area_b = np.clip(boxes_b[:, 2:] - boxes_b[:, :2], 0.0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def match_detections(
    predictions: np.ndarray, ground_truth: np.ndarray, iou_threshold: float
) -> tuple[set[int], set[int]]:
    """Greedily match predictions to GT in descending confidence order."""
    if not len(predictions) or not len(ground_truth):
        return set(), set()

    overlaps = pairwise_iou(predictions[:, :4], ground_truth)
    matched_predictions: set[int] = set()
    matched_ground_truth: set[int] = set()
    for prediction_index in np.argsort(-predictions[:, 4]):
        candidate_indices = np.argsort(-overlaps[prediction_index])
        for ground_truth_index in candidate_indices:
            if overlaps[prediction_index, ground_truth_index] < iou_threshold:
                break
            if int(ground_truth_index) not in matched_ground_truth:
                matched_predictions.add(int(prediction_index))
                matched_ground_truth.add(int(ground_truth_index))
                break
    return matched_predictions, matched_ground_truth


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_inference(
    model: torch.nn.Module,
    image_path: Path,
    image_size: int,
    device: torch.device,
    confidence_floor: float,
    nms_iou: float,
    box_encoding: str,
    anchor_size: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.inference_mode():
        raw_predictions = model(tensor.to(device))
        detections = decode_predictions(
            raw_predictions,
            conf_thres=confidence_floor,
            iou_thres=nms_iou,
            box_encoding=box_encoding,
            anchor_size=anchor_size,
        )[0]

    return detections.cpu().numpy(), image


def calculate_ap(
    frames: list[FrameEvaluation], iou_threshold: float
) -> tuple[float, int]:
    """Calculate single-class AP using 101-point interpolated precision."""
    total_ground_truth = sum(
        int(np.count_nonzero(frame.ground_truth_bands >= 0)) for frame in frames
    )
    if total_ground_truth == 0:
        return math.nan, 0

    detections: list[tuple[float, int, int]] = []
    for frame_index, frame in enumerate(frames):
        for prediction_index, prediction in enumerate(frame.predictions):
            if frame.prediction_bands[prediction_index] >= 0:
                detections.append((float(prediction[4]), frame_index, prediction_index))
    detections.sort(key=lambda item: item[0], reverse=True)

    matched_ground_truth = [
        np.zeros(len(frame.ground_truth), dtype=bool) for frame in frames
    ]
    true_positives = np.zeros(len(detections), dtype=np.float64)
    false_positives = np.zeros(len(detections), dtype=np.float64)

    for detection_rank, (_, frame_index, prediction_index) in enumerate(detections):
        frame = frames[frame_index]
        in_range_gt = np.flatnonzero(frame.ground_truth_bands >= 0)
        if not len(in_range_gt):
            false_positives[detection_rank] = 1.0
            continue

        prediction = frame.predictions[prediction_index : prediction_index + 1]
        overlaps = pairwise_iou(prediction[:, :4], frame.ground_truth[in_range_gt])[0]
        for candidate in np.argsort(-overlaps):
            if overlaps[candidate] < iou_threshold:
                break
            gt_index = int(in_range_gt[candidate])
            if not matched_ground_truth[frame_index][gt_index]:
                matched_ground_truth[frame_index][gt_index] = True
                true_positives[detection_rank] = 1.0
                break
        else:
            false_positives[detection_rank] = 1.0

    cumulative_tp = np.cumsum(true_positives)
    cumulative_fp = np.cumsum(false_positives)
    recalls = cumulative_tp / total_ground_truth
    precisions = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    recall_levels = np.linspace(0.0, 1.0, 101)
    interpolated_precision = [
        np.max(precisions[recalls >= recall]) if np.any(recalls >= recall) else 0.0
        for recall in recall_levels
    ]
    return float(np.mean(interpolated_precision)), total_ground_truth


def draw_visualization(
    image: np.ndarray,
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    output_path: Path,
) -> None:
    height, width = image.shape[:2]
    canvas = image.copy()
    for x1, y1, x2, y2 in ground_truth:
        cv2.rectangle(
            canvas,
            (int(x1 * width), int(y1 * height)),
            (int(x2 * width), int(y2 * height)),
            (0, 255, 0),
            3,
        )
    for x1, y1, x2, y2, score in predictions:
        point_a = (int(x1 * width), int(y1 * height))
        point_b = (int(x2 * width), int(y2 * height))
        cv2.rectangle(canvas, point_a, point_b, (0, 0, 255), 3)
        cv2.putText(
            canvas,
            f"{score:.2f}",
            (point_a[0], max(18, point_a[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Failed to save visualization: {output_path}")


def evaluate(args: argparse.Namespace) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.frames_dir.is_dir():
        raise FileNotFoundError(f"Eval frames directory not found: {args.frames_dir}")
    if not args.labels_dir.is_dir():
        raise FileNotFoundError(f"Eval labels directory not found: {args.labels_dir}")
    if args.eval_fps <= 0 or args.source_fps <= 0:
        raise ValueError("FPS values must be positive")
    if not 0.0 <= args.conf_thres <= 1.0:
        raise ValueError("--conf-thres must be between 0 and 1")
    if not 0.0 <= args.ap_conf_floor <= 1.0:
        raise ValueError("--ap-conf-floor must be between 0 and 1")
    if not 0.0 <= args.nms_iou <= 1.0 or not 0.0 <= args.match_iou <= 1.0:
        raise ValueError("IoU thresholds must be between 0 and 1")
    if args.vis_limit < 0:
        raise ValueError("--vis-limit cannot be negative")

    image_paths = sorted(
        path
        for path in args.frames_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No eval images found in {args.frames_dir}")

    parsed_names = {path: parse_frame_name(path.stem) for path in image_paths}
    clip_start_indices: dict[str, int] = {}
    for clip, frame_index in parsed_names.values():
        clip_start_indices[clip] = min(
            clip_start_indices.get(clip, frame_index), frame_index
        )

    device = choose_device()
    model, checkpoint_meta = load_checkpoint(args.checkpoint, map_location=device)
    model = model.to(device)
    image_size = int(checkpoint_meta.get("img_size", 512))
    box_encoding = checkpoint_meta.get("box_encoding", LEGACY_BOX_ENCODING)
    anchor_size = tuple(
        float(value)
        for value in checkpoint_meta.get("anchor_size", DEFAULT_ANCHOR_SIZE)
    )
    ap_conf_floor = min(args.ap_conf_floor, args.conf_thres)

    frames: list[FrameEvaluation] = []
    for image_number, image_path in enumerate(image_paths):
        clip, frame_index = parsed_names[image_path]
        label_path = args.labels_dir / f"{image_path.stem}.txt"
        ground_truth = load_ground_truth(label_path)
        predictions, image = run_inference(
            model,
            image_path,
            image_size,
            device,
            ap_conf_floor,
            args.nms_iou,
            box_encoding,
            anchor_size,
        )
        keep_visualization = args.save_vis and image_number < args.vis_limit

        gt_bands = np.asarray(
            [get_distance_band(float(box[3] - box[1])) for box in ground_truth],
            dtype=np.int8,
        )
        pred_bands = np.asarray(
            [get_distance_band(float(box[3] - box[1])) for box in predictions],
            dtype=np.int8,
        )
        frames.append(
            FrameEvaluation(
                path=image_path,
                clip=clip,
                frame_index=frame_index,
                ground_truth=ground_truth,
                ground_truth_bands=gt_bands,
                predictions=predictions,
                prediction_bands=pred_bands,
                image=image if keep_visualization else None,
            )
        )

    true_positives = np.zeros(2, dtype=np.int64)
    false_negatives = np.zeros(2, dtype=np.int64)
    false_positives = np.zeros(2, dtype=np.int64)
    gt_counts = np.zeros(3, dtype=np.int64)
    fp_counts = np.zeros(2, dtype=np.int64)
    first_detection: dict[tuple[str, int], float] = {}

    for frame in frames:
        for band in range(2):
            gt_counts[band] += np.count_nonzero(frame.ground_truth_bands == band)
        gt_counts[2] += np.count_nonzero(frame.ground_truth_bands < 0)

        valid_gt_indices = np.flatnonzero(frame.ground_truth_bands >= 0)
        valid_prediction_indices = np.flatnonzero(
            (frame.prediction_bands >= 0) & (frame.predictions[:, 4] >= args.conf_thres)
        )
        valid_predictions = frame.predictions[valid_prediction_indices]
        valid_ground_truth = frame.ground_truth[valid_gt_indices]
        matched_predictions, matched_ground_truth = match_detections(
            valid_predictions,
            valid_ground_truth,
            args.match_iou,
        )

        for local_gt_index, gt_index in enumerate(valid_gt_indices):
            band = int(frame.ground_truth_bands[gt_index])
            if local_gt_index in matched_ground_truth:
                true_positives[band] += 1
                elapsed = (
                    frame.frame_index - clip_start_indices[frame.clip]
                ) / args.source_fps
                key = (frame.clip, band)
                first_detection[key] = min(first_detection.get(key, elapsed), elapsed)
            else:
                false_negatives[band] += 1

        for local_prediction_index, prediction_index in enumerate(
            valid_prediction_indices
        ):
            if local_prediction_index not in matched_predictions:
                band = int(frame.prediction_bands[prediction_index])
                false_positives[band] += 1
                fp_counts[band] += 1

        if frame.image is not None:
            draw_visualization(
                frame.image,
                frame.ground_truth,
                frame.predictions[
                    (frame.predictions[:, 4] >= args.conf_thres)
                    & (frame.prediction_bands >= 0)
                ],
                args.out_dir / frame.path.name,
            )

    print(
        f"Checkpoint: {args.checkpoint} | device: {device} | "
        f"epoch: {checkpoint_meta.get('epoch', 'unknown')} | img_size: {image_size} | "
        f"box encoding: {box_encoding}"
    )
    print(
        f"Eval frames: {len(frames)} | conf threshold: {args.conf_thres:.3f} | "
        f"match IoU: {args.match_iou:.2f}"
    )
    print(
        "GT boxes: "
        + ", ".join(f"{BAND_NAMES[index]}={gt_counts[index]}" for index in range(2))
        + f", >400 m={gt_counts[2]}"
    )

    total_frames = len(frames)
    sampled_duration_minutes = total_frames / args.eval_fps / 60.0
    print("\nMetrics by distance band")
    print(
        f"{'Band':<12}{'TP':>7}{'FN':>7}{'FP':>7}"
        f"{'Detection':>12}{'Precision':>12}{'FA/min*':>12}{'FA/min':>12}"
    )
    for band, name in enumerate(BAND_NAMES):
        gt_total = int(true_positives[band] + false_negatives[band])
        prediction_total = int(true_positives[band] + false_positives[band])
        detection_rate = true_positives[band] / gt_total if gt_total else math.nan
        precision = (
            true_positives[band] / prediction_total if prediction_total else math.nan
        )
        # The task formula is shown literally; the corrected rate uses 5 sampled fps.
        task_false_alarms_per_minute = fp_counts[band] * 60.0 / total_frames
        elapsed_false_alarms_per_minute = (
            fp_counts[band] / sampled_duration_minutes
            if sampled_duration_minutes
            else math.nan
        )
        print(
            f"{name:<12}{true_positives[band]:>7}{false_negatives[band]:>7}"
            f"{false_positives[band]:>7}{detection_rate:>12.3f}"
            f"{precision:>12.3f}{task_false_alarms_per_minute:>12.2f}"
            f"{elapsed_false_alarms_per_minute:>12.2f}"
        )

    print("* FA/min uses the task formula FP * 60 / N_frames.")
    print(
        f"  Time-adjusted FA/min uses {args.eval_fps:g} sampled frames/s "
        f"({sampled_duration_minutes:.2f} evaluated minutes)."
    )

    average_precision, ap_ground_truth_count = calculate_ap(frames, args.match_iou)
    print(
        f"\nmAP@0.5 over both distance bands: {average_precision:.4f} "
        f"(in-band GT={ap_ground_truth_count}, AP confidence floor={ap_conf_floor:.3f})"
    )

    print("\nTime to first correct detection by clip")
    clips = sorted(clip_start_indices)
    for clip in clips:
        values = []
        for band, name in enumerate(BAND_NAMES):
            elapsed = first_detection.get((clip, band))
            value = f"{elapsed:.2f}s" if elapsed is not None else "-"
            values.append(f"{name}: {value}")
        print(f"  {clip}: " + ", ".join(values))

    if args.save_vis:
        saved_count = min(len(frames), args.vis_limit)
        print(f"\nSaved {saved_count} visualizations to {args.out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the aerial vehicle detector on held-out eval data"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/checkpoints/best_model.pt"),
    )
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames/eval"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels/eval"))
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--ap-conf-floor", type=float, default=0.001)
    parser.add_argument(
        "--eval-fps",
        type=float,
        default=5.0,
        help="Sampling rate of extracted eval frames; used for time-adjusted FA/min.",
    )
    parser.add_argument(
        "--source-fps",
        type=float,
        default=30.0,
        help="Original video FPS; used to calculate time to first detection.",
    )
    parser.add_argument("--save-vis", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval_vis"))
    parser.add_argument(
        "--vis-limit",
        type=int,
        default=20,
        help="Maximum visualizations to save when --save-vis is enabled.",
    )
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
