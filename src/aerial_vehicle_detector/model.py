"""Lightweight single-class aerial vehicle detector (< 500k parameters).

The network is a fully-convolutional CNN over a single stride-8 feature scale.
It is intentionally small because the task caps the parameter budget at 500k.

Output tensor: ``(B, 5, H // OUTPUT_STRIDE, W // OUTPUT_STRIDE)`` with channels
``[obj_logit, cx, cy, w, h]``. The box channels are raw logits; call
:func:`decode_predictions` to turn them into normalized boxes.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

# stem (stride 2) -> stage1 (stride 2) -> stage2 (stride 2) -> stage3 (stride 1)
OUTPUT_STRIDE = 8
LEGACY_BOX_ENCODING = "legacy_global_v1"
BOX_ENCODING = "cell_anchor_v1"
DEFAULT_ANCHOR_SIZE = (0.04, 0.04)


class DSConv(nn.Module):
    """Depthwise-separable convolution: depthwise 3x3 followed by pointwise 1x1."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.SiLU(inplace=True)

        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.dw(x)))
        x = self.act2(self.bn2(self.pw(x)))
        return x


class AerialGridDetector(nn.Module):
    """Fully-convolutional detector: one prediction per ``OUTPUT_STRIDE`` cell.

    The spatial resolution is inherited from the input (``H / OUTPUT_STRIDE``),
    so the network keeps its native feature map instead of resampling it.
    """

    def __init__(self, base_ch: int = 64) -> None:
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            DSConv(c1, c1, stride=1),
            DSConv(c1, c2, stride=2),
        )
        self.stage2 = nn.Sequential(
            DSConv(c2, c2, stride=1),
            DSConv(c2, c3, stride=2),
        )
        self.stage3 = nn.Sequential(
            DSConv(c3, c3, stride=1),
            DSConv(c3, c3, stride=1),
        )
        self.head = nn.Conv2d(c3, 5, kernel_size=1)
        # Start with a low objectness prior (p ~ 0.01, as in YOLO) so the
        # objectness channel is not swamped by the vast number of negatives.
        nn.init.constant_(self.head.bias, 0.0)
        self.head.bias.data[0] = -4.6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_model(max_params: int = 500_000, base_ch: int = 64) -> AerialGridDetector:
    """Build the detector and assert it stays under ``max_params`` (Rule 5)."""
    model = AerialGridDetector(base_ch=base_ch)
    total, _ = count_parameters(model)
    if total >= max_params:
        raise ValueError(
            f"parameter budget exceeded: {total:,} >= {max_params:,} "
            f"(base_ch={base_ch})"
        )
    return model


def _box_iou(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """IoU between a single ``xyxy`` box and a set of ``xyxy`` boxes."""
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_a = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_b = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
        boxes[:, 3] - boxes[:, 1]
    ).clamp(min=0)
    return inter / (area_a + area_b - inter + 1e-9)


def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thres: float) -> list[int]:
    """Greedy non-maximum suppression over ``xyxy`` boxes."""
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0])
        keep.append(i)
        if order.numel() == 1:
            break
        ious = _box_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thres]
    return keep


def decode_predictions(
    pred: torch.Tensor,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 300,
    box_encoding: str = LEGACY_BOX_ENCODING,
    anchor_size: tuple[float, float] | None = None,
) -> list[torch.Tensor]:
    """Decode raw output into per-image boxes.

    ``pred`` is the raw model output ``(B, 5, H, W)``. Returns a list with one
    float tensor per image, each of shape ``(N, 5)`` holding
    ``x1, y1, x2, y2, score`` normalized to ``[0, 1]``, sorted by confidence.
    """
    if pred.ndim != 4 or pred.shape[1] != 5:
        raise ValueError(f"expected (B, 5, H, W), got {tuple(pred.shape)}")

    obj = torch.sigmoid(pred[:, 0])
    if box_encoding == LEGACY_BOX_ENCODING:
        box = torch.sigmoid(pred[:, 1:5])
        cx, cy, bw, bh = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
    elif box_encoding == BOX_ENCODING:
        if anchor_size is None or len(anchor_size) != 2:
            raise ValueError("cell_anchor_v1 decoding requires a width/height anchor")
        grid_h, grid_w = pred.shape[2:]
        grid_y, grid_x = torch.meshgrid(
            torch.arange(grid_h, device=pred.device, dtype=pred.dtype),
            torch.arange(grid_w, device=pred.device, dtype=pred.dtype),
            indexing="ij",
        )
        cx = (grid_x.unsqueeze(0) + torch.sigmoid(pred[:, 1])) / grid_w
        cy = (grid_y.unsqueeze(0) + torch.sigmoid(pred[:, 2])) / grid_h
        anchor_w, anchor_h = anchor_size
        bw = torch.exp(pred[:, 3].clamp(-5.0, 5.0)) * anchor_w
        bh = torch.exp(pred[:, 4].clamp(-5.0, 5.0)) * anchor_h
    else:
        raise ValueError(f"unsupported box encoding: {box_encoding}")

    x1 = (cx - bw / 2).clamp(0.0, 1.0)
    y1 = (cy - bh / 2).clamp(0.0, 1.0)
    x2 = (cx + bw / 2).clamp(0.0, 1.0)
    y2 = (cy + bh / 2).clamp(0.0, 1.0)

    results: list[torch.Tensor] = []
    for b in range(pred.shape[0]):
        scores = obj[b].reshape(-1)
        mask = scores > conf_thres
        scores = scores[mask]
        if scores.numel() == 0:
            results.append(torch.zeros((0, 5), device=pred.device))
            continue

        coords = torch.stack(
            [
                x1[b].reshape(-1)[mask],
                y1[b].reshape(-1)[mask],
                x2[b].reshape(-1)[mask],
                y2[b].reshape(-1)[mask],
            ],
            dim=1,
        )
        keep = _nms(coords, scores, iou_thres)[:max_det]
        boxes = coords[keep]
        results.append(torch.cat([boxes, scores[keep].unsqueeze(1)], dim=1))
    return results


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> tuple[AerialGridDetector, dict]:
    """Load a checkpoint saved by ``src/train.py``.

    Returns the model in eval mode plus its metadata (epoch, img_size, ...).
    """
    ckpt = torch.load(path, map_location=map_location)
    model = AerialGridDetector(base_ch=int(ckpt.get("base_ch", 64)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, meta
