"""Prepare overlapping ECG excerpts and their aligned wavelet coefficients."""

from copy import deepcopy
from dataclasses import dataclass
from math import floor

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from biosigpy.ecg.waveletbank import WaveletBank, waveletbank
from biosigpy.tools._validation import as_positive_real_scalar, as_real_vector


@dataclass(slots=True)
class WaveletContext:
    """Private timing constants in seconds and zero-based scale indices."""

    fs: float
    initial_exclusion: float = 0.050
    pre_beat_context: float = 0.2
    post_beat_context: float = 0.45
    primary_scale: int = 3
    fallback_scale: int = 4
    crossing_scale: int = 2
    fallback_crossing_scale: int = 3


@dataclass(slots=True)
class WaveletBlock:
    """Inclusive recording indices for the raw and retained samples."""

    start: int
    stop: int
    first: int
    last: int
    coefficients: np.ndarray | None = None


@dataclass(slots=True)
class Wavelets:
    """Five aligned scales for one ECG, optionally retained for reuse."""

    ecg: np.ndarray
    fs: float
    filters: WaveletBank
    blocks: list[WaveletBlock]


def validate_wavelet_inputs(ecg, sampling_frequency, wavelets, filter_bank):
    """Validate shared inputs even when no beat requires a transform."""
    fs = as_positive_real_scalar(sampling_frequency, name="sampling_frequency")
    signal = as_real_vector(ecg, name="ecg")
    if not signal.size or not np.isfinite(signal).all():
        raise ValueError("ecg must be a nonempty finite vector")
    if filter_bank is not None and (
        not isinstance(filter_bank, WaveletBank)
        or filter_bank.sampling_frequency != fs
        or len(filter_bank.coefficients) != 5
        or filter_bank.lengths.shape != (5,)
        or filter_bank.delays.shape != (5,)
    ):
        raise ValueError("Supply a wavelet bank for this sampling frequency")

    if wavelets is not None:
        if (
            not isinstance(wavelets, Wavelets)
            or wavelets.fs != fs
            or not np.array_equal(wavelets.ecg, signal)
            or any(block.coefficients is None for block in wavelets.blocks)
        ):
            raise ValueError("Supply retained wavelets for this ECG and sampling frequency")
    return signal, fs


def prepare_wavelets(
    ecg: ArrayLike,
    sampling_frequency: float,
    retain: bool,
    wavelets: Wavelets | None = None,
    filter_bank: WaveletBank | None = None,
) -> tuple[Wavelets, WaveletContext]:
    """Prepare excerpts or reuse a retained transform of the same ECG."""
    signal, fs = validate_wavelet_inputs(ecg, sampling_frequency, wavelets, filter_bank)

    # Each recording gets a fresh context even when reusing the transform.
    context = WaveletContext(fs)
    if wavelets is not None:
        return wavelets, context

    bank = waveletbank(fs) if filter_bank is None else filter_bank
    if retain:
        # Keep the original ECG and filters independent of subsequent caller edits.
        signal = signal.copy()
        if filter_bank is not None:
            bank = deepcopy(bank)

    # Only the samples outside the overlap advance the next excerpt.
    block_length = 2**16 / 250 * fs
    overlap = 2 * fs - 1
    if fs == 250:
        overlap += bank.lengths[-1] + bank.delays[-1]
    if floor(block_length + 0.5) - overlap < 1:
        raise ValueError("The excerpt length must exceed the overlap")

    blocks = []
    position = 0.0
    while True:
        # Round both limits from the same unrounded start for fractional rates.
        start = floor(position + 0.5)
        stop = min(floor(position + block_length + 0.5), signal.size) - 1
        first, last = start, stop
        if fs == 250:
            # All scales share the reference excerpt of the coarsest filter.
            first += int(bank.lengths[-1]) - 1
            last -= int(bank.delays[-1])
        if first > last or stop - start + 1 < bank.lengths.max():
            raise ValueError("The ECG is too short for the five-scale wavelet bank")

        block = WaveletBlock(start, stop, first, last)
        if retain:
            block.coefficients = wavelet_block(signal, bank, block)
        blocks.append(block)
        if stop == signal.size - 1:
            break
        position = stop + 1 - overlap

    return Wavelets(signal, fs, bank, blocks), context


def wavelet_support(bank: WaveletBank, block: WaveletBlock) -> np.ndarray:
    """Return inclusive recording limits with full filter support per scale."""
    first = np.maximum(block.first, block.start + bank.lengths - 1 - bank.delays)
    last = np.minimum(block.last, block.stop - bank.delays)
    return np.stack((first, last))


def wavelet_block(ecg: np.ndarray, bank: WaveletBank, block: WaveletBlock) -> np.ndarray:
    """Filter one excerpt. Row zero corresponds to block.first on the ECG grid."""
    samples = ecg[block.start : block.stop + 1]
    coefficients = np.zeros((block.last - block.first + 1, 5))
    support = wavelet_support(bank, block)
    for scale, kernel in enumerate(bank.coefficients):
        # Causal output k + delay belongs to ECG sample k. Leave padding at zero.
        first, last = support[:, scale]
        delay = bank.delays[scale]
        filtered = lfilter(kernel, 1, samples)
        coefficients[first - block.first : last - block.first + 1, scale] = filtered[
            first - block.start + delay : last - block.start + delay + 1
        ]
    return coefficients


def search_coefficients(
    bank: WaveletBank, block: WaveletBlock, coefficients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mask unsupported rows for searches and return excerpt-relative limits."""
    support = wavelet_support(bank, block) - block.first
    # Keep the zero-padded coefficients intact for RMS and amplitude references.
    masked = coefficients.copy()
    for scale, (first, last) in enumerate(support.T):
        masked[:first, scale] = np.nan
        masked[last + 1 :, scale] = np.nan
    return support, masked
