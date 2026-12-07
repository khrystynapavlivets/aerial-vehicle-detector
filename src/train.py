from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from aerial_vehicle_detector.model import (
    OUTPUT_STRIDE,
    build_model,
    count_parameters,
)


class AerialTrainDataset(Dataset):
    """Датасет для навчання на кадрах і YOLO-мітках (class cx cy w h)."""

    def __init__(
        self,
        frames_dir: Path,
        labels_dir: Path,
        img_size: int = 512,
    ) -> None:
        self.frames_dir = frames_dir
        self.labels_dir = labels_dir
        self.img_size = img_size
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
            raise RuntimeError(f"Не знайдено зображень у {frames_dir}")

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
            raise RuntimeError(f"Не вдалося прочитати кадр {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA
        )

        tensor_img = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0

        # target: (5, G, G) -> [obj, cx, cy, w, h]
        target = torch.zeros((5, self.grid_size, self.grid_size), dtype=torch.float32)
        for cx, cy, w, h in self._load_boxes(img_path.stem):
            gx = min(max(int(cx * self.grid_size), 0), self.grid_size - 1)
            gy = min(max(int(cy * self.grid_size), 0), self.grid_size - 1)
            target[0, gy, gx] = 1.0
            target[1, gy, gx] = cx
            target[2, gy, gx] = cy
            target[3, gy, gx] = w
            target[4, gy, gx] = h

        return tensor_img, target


def compute_loss(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, float, float]:
    obj_logits = pred[:, 0]
    obj_target = target[:, 0]
    obj_loss = F.binary_cross_entropy_with_logits(obj_logits, obj_target)

    pos_mask = obj_target > 0.5
    if pos_mask.any():
        pred_box = torch.sigmoid(pred[:, 1:5]).permute(0, 2, 3, 1)[pos_mask]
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/checkpoints"))
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = get_device()
    full_ds = AerialTrainDataset(
        frames_dir=Path("data/frames/train"),
        labels_dir=Path("data/labels/train"),
        img_size=args.img_size,
    )

    indices = list(range(len(full_ds)))
    random.shuffle(indices)
    val_count = max(1, int(len(indices) * args.val_split))
    val_ds = Subset(full_ds, indices[:val_count])
    train_ds = Subset(full_ds, indices[val_count:])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(max_params=500_000, base_ch=args.base_ch).to(device)
    total_p, trainable_p = count_parameters(model)
    print(
        f"Device: {device} | Params: {total_p:,} (trainable: {trainable_p:,}) | "
        f"Grid: {full_ds.grid_size}x{full_ds.grid_size} | "
        f"Train: {len(train_ds)} | Val(from train): {len(val_ds)}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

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
            f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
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
                },
                ckpt_path,
            )

    print(
        f"Done. Best val_loss (on train split): {best_val_loss:.4f} -> {args.save_dir / 'best_model.pt'}"
    )


if __name__ == "__main__":
    main()
