"""Shared code for the aerial vehicle detector (model + decoding helpers)."""

from aerial_vehicle_detector.model import (
    OUTPUT_STRIDE,
    AerialGridDetector,
    build_model,
    count_parameters,
    decode_predictions,
    load_checkpoint,
)

__all__ = [
    "OUTPUT_STRIDE",
    "AerialGridDetector",
    "build_model",
    "count_parameters",
    "decode_predictions",
    "load_checkpoint",
]
