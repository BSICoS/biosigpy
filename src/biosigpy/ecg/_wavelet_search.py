"""Fiducial searches on one wavelet scale, using zero-based samples."""

from typing import Literal

import numpy as np
from scipy.signal import find_peaks


def _peaks(signal: np.ndarray) -> np.ndarray:
    """Find interior peaks, ignoring NaNs and keeping original sample indices."""
    if np.isnan(signal).any():
        valid = np.flatnonzero(~np.isnan(signal))
        return valid[find_peaks(signal[valid])[0]]
    return find_peaks(signal)[0]


def modulus_maxima(
    signal: np.ndarray, first_sample: int, threshold: float, polarity: int
) -> np.ndarray:
    """Find local maxima of the magnitude at or above the threshold.

    Polarity +1 or -1 keeps positive or negative peaks. Zero keeps both.
    Flat peaks use the earlier middle sample in search order.
    """
    magnitude = np.abs(signal)
    peaks = _peaks(magnitude)
    return peaks[
        (peaks >= first_sample)
        & (magnitude[peaks] >= threshold)
        & (np.sign(signal[peaks]) * polarity >= 0)
    ]


def adjacent_extremum(
    direction: Literal["before", "after"], signal: np.ndarray, reference: int
) -> int | None:
    """Locate the nearest interior extremum relative to the reference sample."""
    step = -1 if direction == "before" else 1
    window = signal[::step]
    maxima = _peaks(window)
    minima = _peaks(-window)
    offsets = [peaks[0] for peaks in (maxima, minima) if peaks.size]
    return reference + step * int(min(offsets)) if offsets else None


def zero_crossing(signal: np.ndarray) -> int | None:
    """Return the sample closest to zero in the first touching or crossing pair."""
    pairs = np.flatnonzero(signal[:-1] * signal[1:] <= 0)
    if not pairs.size:
        return None
    index = int(pairs[0])
    if abs(signal[index + 1]) < abs(signal[index]):
        index += 1
    return index


def wave_boundary(
    side: Literal["onset", "offset"],
    peak: int | None,
    signal: np.ndarray,
    factor: float,
    support: np.ndarray,
) -> tuple[int | float | None, int | float | None]:
    """Search outward from an outer slope for a boundary and the limit reached.

    The signal includes the peak at the end for onset and at the start for
    offset. Support and peak use excerpt coordinates. A search that runs into
    padding keeps its last supported sample but leaves the boundary missing.
    """
    if peak is None or not signal.size:
        return None, None
    if not support[0] <= peak <= support[1]:
        return np.nan, np.nan

    if side == "onset":
        signal = signal[::-1]
        step = -1
        available = peak - support[0]
    else:
        step = 1
        available = support[1] - peak

    # Offset one is the first sample beyond the slope peak.
    window_length = signal.size - 1
    distance = min(available, window_length)
    magnitude = np.abs(signal[1 : distance + 1])
    below = np.flatnonzero(magnitude < abs(signal[0]) / factor)
    minima = _peaks(-magnitude)
    offsets = [hits[0] for hits in (below, minima) if hits.size]
    if offsets:
        boundary = peak + step * (int(min(offsets)) + 1)
        return boundary, boundary

    limit = peak + step * int(distance)
    return (np.nan if available < window_length else limit), limit
