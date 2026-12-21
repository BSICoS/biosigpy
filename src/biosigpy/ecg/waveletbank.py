"""Quadratic-spline wavelet filters for ECG processing."""

from math import ceil, copysign, floor
from typing import NamedTuple

import numpy as np
from scipy.signal import resample_poly

from biosigpy.tools._validation import as_positive_real_scalar


__all__ = ["WaveletBank", "waveletbank"]


class WaveletBank(NamedTuple):
    """Reusable filters for recordings at the same sampling frequency.

    Attributes
    ----------
    sampling_frequency : float
        ECG sampling frequency in Hz.
    coefficients : tuple of numpy.ndarray
        Five causal FIR impulse responses from finest to coarsest scale.
    lengths : numpy.ndarray
        Number of taps per scale.
    delays : numpy.ndarray
        Integer alignment offsets in ECG samples, one per scale.
    """

    sampling_frequency: float
    coefficients: tuple[np.ndarray, ...]
    lengths: np.ndarray
    delays: np.ndarray


def waveletbank(sampling_frequency: float) -> WaveletBank:
    """Prepare the five ECG wavelet filters for a sampling frequency.

    Parameters
    ----------
    sampling_frequency : float
        Positive finite ECG sampling frequency in Hz.

    Returns
    -------
    WaveletBank
        The 250 Hz quadratic-spline filters or their antialiased responses
        at the requested frequency. Prepare the bank once for recordings
        at the same frequency. Each ECG still needs its own transform.

    Examples
    --------
    >>> bank = waveletbank(250)
    >>> bank.delays.tolist()
    [0, 2, 6, 14, 30]
    """
    fs = as_positive_real_scalar(sampling_frequency, name="sampling_frequency")
    up, down = _rate_ratio(fs / 500)

    # Build the equivalent quadratic-spline FIR at each dyadic scale.
    smoothing_taps = np.array([1, 3, 3, 1]) / 8
    difference_taps = [2, -2]
    accumulated_lowpass = np.ones(1)
    coefficients = []
    for scale in range(5):
        spacing = 2**scale
        difference = np.zeros(spacing + 1)
        difference[::spacing] = difference_taps
        reference = np.convolve(accumulated_lowpass, difference)

        if fs == 250:
            coefficients.append(reference)
        else:
            coefficients.append(_resample_scale(reference, fs, up, down))

        # The next scale includes the smoothing from all finer scales.
        if scale < 4:
            smoothing = np.zeros(3 * spacing + 1)
            smoothing[::spacing] = smoothing_taps
            accumulated_lowpass = np.convolve(accumulated_lowpass, smoothing)

    lengths = np.array([kernel.size for kernel in coefficients])
    delays = (lengths - 1) // 2
    return WaveletBank(fs, tuple(coefficients), lengths, delays)


def _rate_ratio(ratio: float) -> tuple[int, int]:
    """Find the first nearest-integer continued fraction within tolerance."""
    value = ratio
    previous_up, up = 0, 1
    previous_down, down = 1, 0
    while True:
        term = int(copysign(floor(abs(value) + 0.5), value))
        previous_up, up = up, term * up + previous_up
        previous_down, down = down, term * down + previous_down
        if abs(up / down - ratio) <= 1e-6 * ratio:
            return abs(up), abs(down)
        value = 1 / (value - term)


def _resample_scale(reference: np.ndarray, fs: float, up: int, down: int) -> np.ndarray:
    """Adapt one centered 250 Hz wavelet response to the ECG grid."""
    half_length = 10
    window = ("kaiser", 5.0)

    # At 500 Hz the center of the even-length reference falls on a sample.
    reference_padding = half_length + 2
    padded_reference = np.pad(reference, reference_padding)
    intermediate = resample_poly(padded_reference, 2, 1, window=window)
    center = 2 * reference_padding + reference.size - 1
    radius = reference.size - 1 + 2 * half_length
    intermediate = intermediate[center - radius : center + radius + 1]

    # Align the center with the ECG grid and retain both antialiasing tails.
    margin = ceil(half_length * max(1, down / up)) + 2
    center_offset = down * ceil((radius + margin) / down)
    padded = np.pad(intermediate, center_offset - radius)
    adapted = resample_poly(padded, up, down, window=window)

    # Extract equal numbers of samples on both sides and enforce antisymmetry.
    output_center = (center_offset // down) * up
    output_radius = ceil(radius * up / down + half_length * max(1, up / down))
    output_lags = np.arange(-output_radius, output_radius + 1)
    coefficients = adapted[output_center + output_lags]
    coefficients = (coefficients - coefficients[::-1]) / 2

    # Match the differentiator slope near zero frequency via the first moment.
    reference_lags = np.arange(reference.size) - (reference.size - 1) / 2
    target_moment = (fs / 250) * np.sum(reference * reference_lags)
    output_moment = np.sum(coefficients * output_lags)
    return coefficients * (target_moment / output_moment)
