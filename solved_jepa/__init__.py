"""solved-jepa-robotics: compact scratch-trained 2-frame CNN with training-only Solved-JEPA."""

from solved_jepa.lowrank import LowRankMLP
from solved_jepa.unified_cnn import UnifiedCNNPolicy, decode_jpeg_frame, pack_jpeg_frames
from solved_jepa.unified_cnn_jepa import (
    ACJepaAux,
    ConvEncoderMultiFrame,
    FrameHistoryBuffer,
    UnifiedCNNJepaPolicy,
    compute_effective_rank,
    compute_per_camera_erank,
    load_unified_cnn_jepa,
)
from solved_jepa.vision import ConvEncoder, SpatialSoftmax, VisionPolicy, random_shift
from solved_jepa.writer import DeltaLayout, forward_with_delta

__all__ = [
    "ACJepaAux",
    "ConvEncoder",
    "ConvEncoderMultiFrame",
    "DeltaLayout",
    "FrameHistoryBuffer",
    "LowRankMLP",
    "SpatialSoftmax",
    "UnifiedCNNJepaPolicy",
    "UnifiedCNNPolicy",
    "VisionPolicy",
    "compute_effective_rank",
    "compute_per_camera_erank",
    "decode_jpeg_frame",
    "forward_with_delta",
    "load_unified_cnn_jepa",
    "pack_jpeg_frames",
    "random_shift",
]
