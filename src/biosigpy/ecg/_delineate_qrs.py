"""QRS morphology shared by the ECG wavelet detector and delineator."""

from math import floor
from typing import NamedTuple

import numpy as np

from biosigpy.ecg._wavelet_search import (
    adjacent_extremum,
    modulus_maxima,
    wave_boundary,
    zero_crossing,
)
from biosigpy.ecg.waveletparams import _Qrs


class _Deflection(NamedTuple):
    """A zero crossing and the scale-2 slope supporting it."""

    sample: int
    slope: int
    value: float


def delineate_qrs(
    position: dict[str, np.ndarray],
    beat_range: range,
    first_sample: int,
    coefficients: np.ndarray,
    support: np.ndarray,
    fs: float,
    params: _Qrs,
    last_annotation: float = 0,
    annotation_type: str | None = None,
) -> tuple[int, float]:
    """Fill QRS fiducials in recording samples for one nonempty beat range.

    The caller supplies recording marks in position["qrs"] and arrays for
    the six outputs. Coefficients and support use excerpt coordinates.
    Return the last usable beat index and the adjusted previous annotation.
    """
    fields = ("qrs_onset", "q", "r", "s", "r_prime", "qrs_offset")
    last_beat = beat_range[-1]
    for i in beat_range:
        qrs = int(position["qrs"][i]) - first_sample
        marks, onset_slope = _locate_qrs(qrs, coefficients, support[:, 1], fs, params)
        if onset_slope is None:
            last_beat = beat_range[-1] - (i - beat_range[0] + 1)
        for field, mark in zip(fields, marks):
            position[field][i] = np.nan if mark is None else first_sample + mark

    # Reconcile a new onset with the previous excerpt's final T or QRS.
    first = beat_range[0]
    onset = position["qrs_onset"][first]
    if onset < last_annotation:
        lead = position["qrs"][first] - onset
        previous = first - 1
        if annotation_type == "t_offset" and lead < (
            position["t_offset"][previous] - position["t"][previous]
        ):
            position["t_offset"][previous] = np.nan
            last_annotation = position["t_prime"][previous]
            if np.isnan(last_annotation):
                last_annotation = position["t"][previous]
        elif annotation_type == "qrs_offset" and lead < (
            position["qrs_offset"][previous] - position["qrs"][previous]
        ):
            last_annotation = position["qrs"][previous]
        if onset < last_annotation:
            position["qrs_onset"][first] = np.nan
    return last_beat, last_annotation


def _samples(seconds: float, fs: float) -> int:
    """Round a nonnegative time span to samples, rounding half ties up."""
    return floor(seconds * fs + 0.5)


def _outward(signal: np.ndarray, start: int, step: int, length: int) -> np.ndarray:
    """Take up to length samples beyond a slope, in search order."""
    if step < 0:
        return signal[max(0, start - length) : start][::-1]
    return signal[start + 1 : start + 1 + length]


def _flanking_slopes(qrs, signal, support, fs, p):
    """Locate the main scale-2 slopes and extend them over same-sign notches."""
    radius = _samples(p.half_window, fs)
    left = adjacent_extremum("before", signal[max(0, qrs - radius) : qrs + 1], qrs)
    right = adjacent_extremum("after", signal[qrs : qrs + radius + 1], qrs)
    if (
        not support[0] <= qrs <= support[1]
        or (left is None and qrs - radius < support[0])
        or (right is None and qrs + radius > support[1])
    ):
        return None

    # Clip the reference window before rounding its sample grid.
    start = max(qrs - p.half_window * fs, 0)
    stop = min(qrs + p.half_window * fs, signal.size - 1)
    first = floor(start + 0.5)
    maximum = np.nanmax(np.abs(signal[first : first + floor(stop - start) + 1]))

    # For same-sign slopes, look on both sides for an opposite slope.
    if left is not None and right is not None and np.sign(signal[left]) == np.sign(signal[right]):
        polarity = -np.sign(signal[right])
        before = modulus_maxima(
            _outward(signal, left, -1, _samples(p.pre_opposite_window, fs)), 1, 0, polarity
        )
        after = modulus_maxima(
            _outward(signal, right, 1, _samples(p.post_opposite_window, fs)), 1, 0, polarity
        )
        # Measure each offset from the slope where its search starts.
        alternate_left = left - int(before[0]) - 1 if before.size else None
        alternate_right = right + int(after[0]) + 1 if after.size else None
        if alternate_right is not None and (
            alternate_left is None or abs(signal[alternate_right]) > abs(signal[alternate_left])
        ):
            right = alternate_right
        elif alternate_left is not None:
            left = alternate_left

    def extend(slope, step, window):
        if slope is None:
            return None, np.nan
        value = signal[slope]
        notches = modulus_maxima(
            _outward(signal, slope, step, _samples(window, fs)),
            1, p.notch_fraction * maximum, np.sign(value),
        )
        if notches.size:
            slope += step * (int(notches[-1]) + 1)
            value = max(value, signal[slope])
        return slope, value

    left, left_value = extend(left, -1, p.pre_peak_window)
    right, right_value = extend(right, 1, p.post_peak_window)
    return left, right, left_value > 0 and right_value < 0, maximum



def _side_waves(qrs, slope, step, positive, w, maximum, fs, p):
    """Search for up to two deflections before or after the main wave."""
    if slope is None:
        return None, None
    if step < 0:
        crossing_window = p.pre_crossing_window
        second_window = p.second_pre_crossing_window
        slope_window = p.pre_slope_window
        notch_window = p.pre_notch_window
        fraction, outer_fraction = p.pre_fraction, p.outer_pre_fraction
        delay, spacing = p.max_pre_delay, p.max_pre_spacing
    else:
        crossing_window = p.post_crossing_window
        second_window = p.second_post_crossing_window
        slope_window = p.post_slope_window
        notch_window = p.post_notch_window
        fraction, outer_fraction = p.post_fraction, p.outer_post_fraction
        delay, spacing = p.max_post_delay, p.max_post_spacing

    # After a negative main wave, locate subsequent crossings on scale 2.
    crossings = w[:, 1] if step > 0 and not positive else w[:, 0]
    slopes = w[:, 1]
    polarity = step if positive else -step

    def find_wave(start, window, sign, outer):
        offset = zero_crossing(_outward(crossings, start, step, _samples(window, fs)))
        if offset is None:
            return None
        sample = start + step * (offset + 1)

        # Include the crossing when looking for its supporting scale-2 slope.
        segment = _outward(slopes, sample - step, step, _samples(slope_window, fs) + 1)
        peaks = modulus_maxima(segment, 1, 0, sign)
        if not peaks.size:
            return None
        peak = sample + step * int(peaks[0])
        value = slopes[peak]

        # For a notched slope, use the outer peak and the larger magnitude.
        if not outer:
            notches = modulus_maxima(
                _outward(slopes, peak, step, _samples(notch_window, fs)),
                1, outer_fraction * maximum, np.sign(value),
            )
            if notches.size:
                peak += step * (int(notches[-1]) + 1)
                value = np.sign(slopes[peak]) * max(abs(value), abs(slopes[peak]))
        threshold = outer_fraction if outer else fraction
        if sign * value < 0 or abs(value) < threshold * maximum:
            return None
        return _Deflection(sample, peak, value)

    inner = find_wave(slope, crossing_window, polarity, False)
    if inner is None:
        return None, None
    outer = find_wave(inner.slope, second_window, -polarity, True)

    # Positive complexes use rounded limits, negative ones use exact durations.
    max_delay = _samples(delay, fs) if positive else delay * fs
    max_spacing = _samples(spacing, fs) if positive else spacing * fs
    if outer is None and step * (inner.sample - qrs) > max_delay:
        inner = None
    elif outer is not None and step * (outer.sample - inner.sample) > max_spacing:
        outer = None
    return inner, outer


def _label_waves(qrs, positive, pre, outer_pre, post, outer_post):
    """Assign Q, R, S and R prime according to polarity and slope strength."""
    before = pre.sample if pre else None
    after = post.sample if post else None
    earlier = outer_pre.sample if outer_pre else None
    later = outer_post.sample if outer_post else None

    if pre is None:
        if positive:
            return None, qrs, after, later
        if post is None:
            return None, None, qrs, None  # QS complex
        return qrs, after, later, None
    if post is None:
        if not positive:
            return earlier, before, qrs, None
        if outer_pre:
            return None, earlier, before, qrs
        return before, qrs, None, None

    # Keep the stronger outer wave, then compare it to the opposite inner wave.
    if outer_pre and outer_post:
        if abs(outer_pre.value) > abs(outer_post.value):
            outer_post = None
        else:
            outer_pre = None
    if outer_post and abs(outer_post.value) > abs(pre.value):
        if positive:
            return None, qrs, after, later
        return qrs, after, later, None
    if outer_pre and abs(outer_pre.value) > abs(post.value):
        if positive:
            return None, earlier, before, qrs
        return earlier, before, qrs, None

    if not positive:
        return None, before, qrs, after
    if not outer_pre and not outer_post:
        if before == qrs:
            if pre.value < 0:
                return before, after, None, None
            return None, before, after, None
        if after == qrs:
            if post.value < 0:
                return None, qrs, after, None
            return qrs, after, None, None
    return before, qrs, after, None



def _locate_qrs(qrs, w, support, fs, p):
    """Locate one complex and its boundaries in excerpt samples."""
    signal = w[:, 1]
    slopes = _flanking_slopes(qrs, signal, support, fs, p)
    if slopes is None:
        return (None,) * 6, None
    left, right, positive, maximum = slopes
    pre, outer_pre = _side_waves(qrs, left, -1, positive, w, maximum, fs, p)
    post, outer_post = _side_waves(qrs, right, 1, positive, w, maximum, fs, p)
    q, r, s, r_prime = _label_waves(qrs, positive, pre, outer_pre, post, outer_post)

    # Trace the boundaries from the slopes of the first and last deflections.
    first = next(mark for mark in (q, r, s) if mark is not None)
    last = next(mark for mark in (r_prime, s, r) if mark is not None)
    onset_factor = p.q_onset_factor if q is not None else p.r_onset_factor
    offset_factor = p.s_offset_factor if r_prime is None and s is not None else p.r_offset_factor

    def trace_onset(mark, factor):
        slope = left
        if mark != qrs:
            slope = pre.slope if mark == pre.sample else outer_pre.slope
        if slope is None:
            return None, np.nan, None
        window = signal[max(0, slope - _samples(p.onset_window, fs)) : slope + 1]
        onset, limit = wave_boundary("onset", slope, window, factor, support)
        return onset, limit, slope

    def trace_offset(mark, factor):
        slope = right
        if mark != qrs:
            slope = post.slope if mark == post.sample else outer_post.slope
        if slope is None:
            return None, np.nan
        window = signal[slope : slope + _samples(p.offset_window, fs) + 1]
        return wave_boundary("offset", slope, window, factor, support)

    # Recheck the morphology if the onset is too far from Q or R.
    onset, limit, onset_slope = trace_onset(first, onset_factor)
    if q is not None and q != qrs and (
        qrs - limit >= p.max_onset_delay * fs or q - limit >= p.max_qdelay * fs
    ):
        first = r
        onset, limit, onset_slope = trace_onset(first, p.r_onset_factor)
        q = None

    if r is not None and first == r and last != r and qrs != r and (
        qrs - limit > p.max_onset_delay * fs or r - limit >= p.max_rdelay * fs
    ):
        first = s
        if r_prime is None:
            r = None
        else:
            # Reclassify S and R prime as Q and R.
            q, r, s, r_prime = s, r_prime, None, None
        onset, _, onset_slope = trace_onset(first, p.s_offset_factor)

    # Recheck the final deflection if the offset is too far from R prime or S.
    offset, limit = trace_offset(last, offset_factor)
    if r_prime is not None and last == r_prime and r_prime != qrs and (
        limit - qrs > p.max_offset_from_qrs * fs or limit - r_prime > p.max_offset_from_rprime * fs
    ):
        last = s
        offset, limit = trace_offset(last, offset_factor)
        r_prime = None
    if s is not None and last == s and first != s and s != qrs and (
        limit - qrs > p.max_offset_from_qrs_for_s * fs or limit - s > p.max_offset_from_s * fs
    ):
        offset, _ = trace_offset(r, p.r_offset_factor)
        s = None

    return (onset, q, r, s, r_prime, offset), onset_slope
