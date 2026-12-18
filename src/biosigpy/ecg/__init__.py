"""Electrocardiogram signal-processing algorithms."""

from biosigpy.ecg.baselineremove import (
    BaselineRemoveResult,
    BaselineRemoveWarning,
    baselineremove,
)
from biosigpy.ecg.pantompkins import pantompkins
from biosigpy.ecg.sloperange import SlopeRangeResult, sloperange
from biosigpy.ecg.waveletbank import WaveletBank, waveletbank
from biosigpy.ecg.waveletparams import WaveletParams, waveletparams

__all__ = [
    "BaselineRemoveResult",
    "BaselineRemoveWarning",
    "SlopeRangeResult",
    "WaveletBank",
    "WaveletParams",
    "baselineremove",
    "pantompkins",
    "sloperange",
    "waveletbank",
    "waveletparams",
]
