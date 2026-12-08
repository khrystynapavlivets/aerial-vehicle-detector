from __future__ import annotations

import argparse
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from aerial_vehicle_detector.model import (
    BOX_ENCODING,
    DEFAULT_ANCHOR_SIZE,
    OUTPUT_STRIDE,
    build_model,
    count_parameters,
)

# Crop side as a fraction of the frame; a side below 1.0 magnifies the objects
# that survive the crop, which is what the far/small end of the data needs.
CROP_SCALE_RANGE = (0.6, 1.0)


def crop_boxes(
    boxes: list[tuple[float, float, float, float]],
    origin_x: float,
    origin_y: float,
    side: float,
) -> list[tuple[float, float, float, float]]:
    """Map normalized boxes into a square crop window, dropping the ones outside."""
    cropped: list[tuple[float, float, float, float]] = []
    for cx, cy, w, h in boxes:
        x1 = max(cx - w / 2, origin_x)
        y1 = max(cy - h / 2, origin_y)
        x2 = min(cx + w / 2, origin_x + side)
        y2 = min(cy + h / 2, origin_y + side)
        new_w = (x2 - x1) / side
        new_h = (y2 - y1) / side
        if new_w <= 0 or new_h <= 0:
            continue
        cropped.append(
            (
                ((x1 + x2) / 2 - origin_x) / side,
                ((y1 + y2) / 2 - origin_y) / side,
                new_w,
                new_h,
            )
        )
    return cropped


def augment_sample(
    image: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    rng: random.Random,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Random scale/crop, flips and mild photometric jitter; train-time only."""
    height, width = image.shape[:2]

    side, origin_x, origin_y = 1.0, 0.0, 0.0
    cropped: list[tuple[float, float, float, float]] = []
    for _ in range(5):
        candidate_side = rng.uniform(*CROP_SCALE_RANGE)
        candidate_x = rng.uniform(0.0, 1.0 - candidate_side)
        candidate_y = rng.uniform(0.0, 1.0 - candidate_side)
        candidate = crop_boxes(boxes, candidate_x, candidate_y, candidate_side)
        if candidate:
            side, origin_x, origin_y, cropped = (
                candidate_side,
                candidate_x,
                candidate_y,
                candidate,
            )
            break

    if cropped:
        window_w = max(1, round(side * width))
        window_h = max(1, round(side * height))
        left = min(round(origin_x * width), width - window_w)
        top = min(round(origin_y * height), height - window_h)
        window = image[top : top + window_h, left : left + window_w]
        image = cv2.resize(window, (width, height), interpolation=cv2.INTER_AREA)
    else:
        # No crop kept a single box; fall back to the full frame.
        cropped = boxes

    if rng.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1])
        cropped = [(1.0 - cx, cy, w, h) for cx, cy, w, h in cropped]
    if rng.random() < 0.5:
        image = np.ascontiguousarray(image[::-1])
        cropped = [(cx, 1.0 - cy, w, h) for cx, cy, w, h in cropped]

    gain = rng.uniform(0.85, 1.15)
    bias = rng.uniform(-15.0, 15.0)
    image = np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    return image, cropped


class AerialTrainDataset(Dataset):
    """Dataset for training on frames with YOLO labels (class cx cy w h)."""

    def __init__(
        self,
        frames_dir: Path,
        labels_dir: Path,
        img_size: int = 512,
        anchor_size: tuple[float, float] = DEFAULT_ANCHOR_SIZE,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.frames_dir = frames_dir
        self.labels_dir = labels_dir
        self.img_size = img_size
        self.anchor_size = anchor_size
        self.augment = augment
        self.rng = random.Random(seed)
        if img_size % OUTPUT_STRIDE != 0:
            raise ValueError(
                f"img_size must be divisible by {OUTPUT_STRIDE}, got {img_size}"
            )
        # The model is fully convolutional, so the prediction grid follows
        # the input resolution instead of a fixed constant.
        self.grid_size = img_size // OUTPUT_STRIDE

        exts = {".jpg", ".jpeg", ".png"}
        self.images = sorted(
            [p for p in frames_dir.iterdir() if p.suffix.lower() in exts]
        )
        if not self.images:
            raise RuntimeError(f"No images found in {frames_dir}")

    def __len__(self) -> int:
        return len(self.images)

    def _load_boxes(self, stem: str) -> list[tuple[float, float, float, float]]:
        lbl_path = self.labels_dir / f"{stem}.txt"
        if not lbl_path.exists():
            return []
        boxes: list[tuple[float, float, float, float]] = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, cx, cy, w, h = map(float, parts[:5])
            if w > 0 and h > 0:
                boxes.append((cx, cy, w, h))
        return boxes

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.images[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read frame {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA
        )
        boxes = self._load_boxes(img_path.stem)
        if self.augment:
            resized, boxes = augment_sample(resized, boxes, self.rng)

        tensor_img = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0

        # target: (5, G, G) -> [obj, local_x, local_y, log_w, log_h]
        target = torch.zeros((5, self.grid_size, self.grid_size), dtype=torch.float32)
        for cx, cy, w, h in boxes:
            gx = min(max(int(cx * self.grid_size), 0), self.grid_size - 1)
            gy = min(max(int(cy * self.grid_size), 0), self.grid_size - 1)
            target[0, gy, gx] = 1.0
            target[1, gy, gx] = cx * self.grid_size - gx
            target[2, gy, gx] = cy * self.grid_size - gy
            target[3, gy, gx] = math.log(max(w, 1e-6) / self.anchor_size[0])
            target[4, gy, gx] = math.log(max(h, 1e-6) / self.anchor_size[1])

        return tensor_img, target


def estimate_anchor_size(
    dataset: AerialTrainDataset, indices: list[int]
) -> tuple[float, float]:
    widths: list[float] = []
    heights: list[float] = []
    for index in indices:
        stem = dataset.images[index].stem
        for _, _, width, height in dataset._load_boxes(stem):
            widths.append(width)
            heights.append(height)
    if not widths:
        return DEFAULT_ANCHOR_SIZE
    return (
        max(0.005, min(statistics.median(widths), 0.5)),
        max(0.005, min(statistics.median(heights), 0.5)),
    )


def split_by_clip(
    dataset: AerialTrainDataset,
    val_split: float,
    requested_clip: str = "auto",
) -> tuple[list[int], list[int], str]:
    clip_indices: dict[str, list[int]] = defaultdict(list)
    for index, image_path in enumerate(dataset.images):
        stem_parts = image_path.stem.rsplit("_f", 1)
        clip_id = (
            stem_parts[0]
            if len(stem_parts) == 2 and stem_parts[1].isdigit()
            else image_path.stem
        )
        clip_indices[clip_id].append(index)

    if len(clip_indices) < 2:
        raise RuntimeError("Clip-based validation requires at least two train clips")

    target_val_count = max(1, round(len(dataset) * val_split))
    if requested_clip == "auto":
        val_clip = min(
            sorted(clip_indices),
            key=lambda clip: abs(len(clip_indices[clip]) - target_val_count),
        )
    else:
        if requested_clip not in clip_indices:
            available = ", ".join(sorted(clip_indices))
            raise ValueError(
                f"Unknown validation clip {requested_clip!r}; available: {available}"
            )
        val_clip = requested_clip

    val_indices = clip_indices[val_clip]
    train_indices = [
        index
        for clip, indices in clip_indices.items()
        if clip != val_clip
        for index in indices
    ]
    if not train_indices or not val_indices:
        raise RuntimeError("Clip split produced an empty train or validation set")
    return train_indices, val_indices, val_clip


def compute_loss(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, float, float]:
    obj_logits = pred[:, 0]
    obj_target = target[:, 0]

    # Normalize sparse positive objectness gradients by the number of objects.
    pos_count = obj_target.sum()
    if pos_count > 0:
        obj_loss = (
            F.binary_cross_entropy_with_logits(obj_logits, obj_target, reduction="sum")
            / pos_count
        )
    else:
        obj_loss = F.binary_cross_entropy_with_logits(obj_logits, obj_target)

    pos_mask = obj_target > 0.5
    if pos_mask.any():
        raw_box = pred[:, 1:5].permute(0, 2, 3, 1)[pos_mask]
        pred_box = torch.cat((torch.sigmoid(raw_box[:, :2]), raw_box[:, 2:4]), dim=1)
        tgt_box = target[:, 1:5].permute(0, 2, 3, 1)[pos_mask]
        box_loss = F.smooth_l1_loss(pred_box, tgt_box, beta=0.05)
    else:
        box_loss = torch.tensor(0.0, device=pred.device)

    total_loss = obj_loss + 5.0 * box_loss
    return total_loss, float(obj_loss.detach()), float(box_loss.detach())


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train lightweight aerial vehicle detector (<500k params)"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--base-ch", type=int, default=64)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument(
        "--val-clip",
        type=str,
        default="auto",
        help="Hold out this source clip; auto selects the clip closest to --val-split",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early stop after this many epochs without a validation improvement",
    )
    parser.add_argument(
        "--no-augment",
        action="store_false",
        dest="augment",
        help="Disable train-time random scale/crop, flips and colour jitter",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/checkpoints"))
    args = parser.parse_args()

    if not 0.0 < args.val_split < 1.0:
        parser.error("--val-split must be between 0 and 1")
    torch.manual_seed(args.seed)

    device = get_device()
    frames_dir = Path("data/frames/train")
    labels_dir = Path("data/labels/train")
    full_ds = AerialTrainDataset(frames_dir, labels_dir, img_size=args.img_size)

    train_indices, val_indices, val_clip = split_by_clip(
        full_ds, args.val_split, args.val_clip
    )
    anchor_size = estimate_anchor_size(full_ds, train_indices)
    full_ds.anchor_size = anchor_size
    val_ds = Subset(full_ds, val_indices)
    # Augmentation is train-only, so the training pairs come from their own view.
    train_ds = Subset(
        AerialTrainDataset(
            frames_dir,
            labels_dir,
            img_size=args.img_size,
            anchor_size=anchor_size,
            augment=args.augment,
            seed=args.seed,
        ),
        train_indices,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(max_params=500_000, base_ch=args.base_ch).to(device)
    total_p, trainable_p = count_parameters(model)
    print(
        f"Device: {device} | Params: {total_p:,} (trainable: {trainable_p:,}) | "
        f"Grid: {full_ds.grid_size}x{full_ds.grid_size} | "
        f"Train: {len(train_ds)} | Val clip: {val_clip} ({len(val_ds)} frames) | "
        f"Anchor(w,h): ({anchor_size[0]:.4f}, {anchor_size[1]:.4f}) | "
        f"Augment: {args.augment}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )
    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss, _, _ = compute_loss(preds, targets)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.detach()) * imgs.size(0)

        tr_loss = tr_loss_sum / max(1, len(train_ds))

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                preds = model(imgs)
                loss, _, _ = compute_loss(preds, targets)
                val_loss_sum += float(loss.detach()) * imgs.size(0)

        val_loss = val_loss_sum / max(1, len(val_ds))
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={tr_loss:.4f} | "
            f"val_loss={val_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            ckpt_path = args.save_dir / "best_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "params": total_p,
                    "img_size": args.img_size,
                    "grid_size": full_ds.grid_size,
                    "base_ch": args.base_ch,
                    "val_loss": best_val_loss,
                    "box_encoding": BOX_ENCODING,
                    "anchor_size": anchor_size,
                    "val_clip": val_clip,
                },
                ckpt_path,
            )
        else:
            epochs_without_improvement += 1

        scheduler.step()

        if epochs_without_improvement >= args.patience:
            print(
                f"Early stop at epoch {epoch}: no validation improvement for "
                f"{args.patience} epochs"
            )
            break

    print(
        f"Done. Best val_loss (clip {val_clip}): {best_val_loss:.4f} -> "
        f"{args.save_dir / 'best_model.pt'}"
    )


if __name__ == "__main__":
    main()
