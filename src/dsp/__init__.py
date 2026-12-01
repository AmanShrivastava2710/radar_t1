"""Signal processing and threshold-comparison classification modules."""

from src.dsp.classifier import ClassificationResult, MotionStateClassifier
from src.dsp.fft_beamforming import (
    RDMapsResult,
    RangeAngleResult,
    compute_composite_rd,
    compute_range_angle_maps,
    compute_rd_maps,
)
from src.dsp.pipeline import FrameAnalysisResult, RadarProcessingPipeline
from src.dsp.signatures import (
    HeightSignatureResult,
    MicroDopplerResult,
    detect_target_and_clutter,
    extract_height_signature,
    extract_micro_doppler,
)

__all__ = [
    "ClassificationResult",
    "FrameAnalysisResult",
    "HeightSignatureResult",
    "MicroDopplerResult",
    "MotionStateClassifier",
    "RDMapsResult",
    "RadarProcessingPipeline",
    "RangeAngleResult",
    "compute_composite_rd",
    "compute_range_angle_maps",
    "compute_rd_maps",
    "detect_target_and_clutter",
    "extract_height_signature",
    "extract_micro_doppler",
]
