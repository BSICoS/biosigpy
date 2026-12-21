"""Wavelet delineation of ECG beats supplied by a detector."""

from collections.abc import Mapping
from math import ceil, floor
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from biosigpy.ecg._delineate_qrs import delineate_qrs
from biosigpy.ecg._wavelet_search import adjacent_extremum, modulus_maxima, wave_boundary, zero_crossing
from biosigpy.ecg._wavelets import Wavelets, prepare_wavelets, search_coefficients, validate_wavelet_inputs
from biosigpy.ecg.waveletbank import WaveletBank
from biosigpy.ecg.waveletparams import WaveletParams, waveletparams
from biosigpy.tools._validation import as_real_vector


__all__ = ["WaveDelResult", "wavedel"]


class WaveDelResult(NamedTuple):
    """Fiducial times in seconds, with one entry per supplied beat.

    The QRS reference is the mark used for delineation. The R wave may
    be absent even when that reference is present. Prime fields identify
    second peaks. Unavailable fiducials are NaN.
    """

    r_wave_times: np.ndarray
    qrs_times: np.ndarray
    p_wave_onset_times: np.ndarray
    p_wave_times: np.ndarray
    p_prime_wave_times: np.ndarray
    p_wave_offset_times: np.ndarray
    qrs_onset_times: np.ndarray
    q_wave_times: np.ndarray
    s_wave_times: np.ndarray
    r_prime_wave_times: np.ndarray
    qrs_offset_times: np.ndarray
    t_wave_onset_times: np.ndarray
    t_wave_times: np.ndarray
    t_prime_wave_times: np.ndarray
    t_wave_offset_times: np.ndarray


# Recording sample fields in the same order as the public time vectors.
_FIELDS = (
    "r", "qrs", "p_onset", "p", "p_prime", "p_offset", "qrs_onset", "q",
    "s", "r_prime", "qrs_offset", "t_onset", "t", "t_prime", "t_offset",
)


def wavedel(
    ecg: ArrayLike,
    sampling_frequency: float,
    beat_times: ArrayLike | None = None,
    wavelets: Wavelets | None = None,
    *,
    filter_bank: WaveletBank | None = None,
    params: WaveletParams | Mapping[str, Mapping[str, object]] | None = None,
    refine_qrs: bool = True,
) -> WaveDelResult:
    """Delineate P, QRS and T waves at supplied ECG beat times.

    Parameters
    ----------
    ecg : array_like
        Finite, uniformly sampled single-lead ECG.
    sampling_frequency : float
        Positive finite sampling frequency in Hz.
    beat_times : array_like
        Required beat times in seconds from the first sample. Supply
        wavedet's qrs_times to include QS complexes, or times from another
        detector. Finite marks must increase strictly on the sample grid.
        NaN keeps its place and separates neighbouring runs of beats.
    wavelets : Wavelets, optional
        Transform retained by wavedet for the same ECG and sampling frequency.
    filter_bank : WaveletBank, optional
        Reusable filters for this sampling frequency. A supplied transform
        takes precedence over the bank.
    params : WaveletParams or mapping, optional
        Complete settings or grouped overrides accepted by waveletparams.
    refine_qrs : bool, optional
        Align marks to the principal QRS deflection when possible. Set to
        False to keep the supplied sample positions.

    Returns
    -------
    WaveDelResult
        Fifteen beat-aligned time vectors in seconds. Empty input marks
        yield empty vectors. Missing wave boundaries do not erase other
        measurable fiducials.

    Examples
    --------
    >>> from biosigpy.ecg import wavedet
    >>> beats = wavedet(ecg, fs, return_wavelets=True)  # doctest: +SKIP
    >>> marks = wavedel(ecg, fs, beats.qrs_times, beats.wavelets)  # doctest: +SKIP
    """
    if beat_times is None:
        raise ValueError("beat_times must be supplied by a detector")
    if not isinstance(refine_qrs, (bool, np.bool_)):
        raise TypeError("refine_qrs must be boolean")
    settings = waveletparams(params)
    times = as_real_vector(np.atleast_1d(beat_times), name="beat_times")
    valid = np.isfinite(times)
    if np.isinf(times).any():
        raise ValueError("beat_times cannot include infinite times")
    output = WaveDelResult(*(np.full(times.size, np.nan) for _ in _FIELDS))
    if not valid.any():
        validate_wavelet_inputs(ecg, sampling_frequency, wavelets, filter_bank)
        return output

    transform, context = prepare_wavelets(ecg, sampling_frequency, True, wavelets, filter_bank)
    fs = context.fs

    # Check physical times before rounding to the ECG sample grid.
    if np.any((times < 0) | (times > (transform.ecg.size - 1) / fs)):
        raise ValueError("Beat times must lie within the ECG")
    samples = np.zeros(times.size, dtype=int)
    samples[valid] = np.floor(times[valid] * fs + 0.5).astype(int)
    if np.any(np.diff(samples[valid]) <= 0):
        raise ValueError("Finite beat times must identify strictly increasing samples")

    if refine_qrs:
        samples[valid] = _refine_marks(samples[valid], transform, settings.refinement)
    output.qrs_times[valid] = samples[valid] / fs

    # Restart beat history at each missing mark, keeping the ECG continuous.
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in edges.reshape(-1, 2):
        marks, inverse = np.unique(samples[start:stop], return_inverse=True)
        position, processed = _delineate_beats(transform, context, marks, settings)
        # Distinct marks can refine to one sample. Keep every input row.
        for field, column in zip(_FIELDS, output):
            if field == "qrs":
                continue
            values = np.full(marks.size, np.nan)
            values[processed] = position[field][:processed.size]
            column[start:stop] = values[inverse] / fs
    return output


def _delineate_beats(transform, context, marks, params):
    """Process each mark once, in the first excerpt with enough context."""
    fs = context.fs
    position = {field: np.full(marks.size, np.nan) for field in _FIELDS}
    processed = np.empty(marks.size, dtype=int)
    count = 0
    last_annotation, annotation_type = 0, None

    for k, block in enumerate(transform.blocks):
        if block.last < marks[0] or block.first > marks[-1]:
            continue
        previous_end = transform.blocks[k - 1].last if k else 0
        first = max(ceil(fs * context.initial_exclusion) - 1, previous_end - block.first - ceil(fs))
        local = marks - block.first
        indices = np.flatnonzero(
            (local >= first) & (local + 1 > context.pre_beat_context * fs)
            & (block.last - marks >= context.post_beat_context * fs)
        )
        if count:
            indices = indices[indices > processed[count - 1]]
        if not indices.size:
            continue
        beats = range(count, count + indices.size)
        count = beats.stop
        processed[beats.start:count] = indices
        position["qrs"][beats.start:count] = marks[indices]

        support, w = search_coefficients(transform.filters, block, block.coefficients)
        last_beat, last_annotation = delineate_qrs(
            position, beats, block.first, w, support, fs, params.qrs, last_annotation, annotation_type
        )

        # Delineate T before P so a preceding T can limit the P search.
        _t_waves(position, beats, block, w, support, context, params.t)
        _check_boundaries(position, count)
        _p_waves(position, beats, block, w, support, context, params.p, last_annotation)
        if last_beat >= 0:
            for field in ("t_offset", "t_prime", "t", "qrs_offset", "qrs"):
                if np.isfinite(position[field][last_beat]):
                    last_annotation = position[field][last_beat]
                    annotation_type = field
                    break

    for field in ("p_onset", "p", "p_prime", "p_offset"):
        values = position[field]
        values[(values >= position["qrs"]) | (values >= position["qrs_onset"])] = np.nan
    return position, processed[:count]


def _check_boundaries(position, count):
    """Discard boundaries that conflict with peaks or the following beat."""
    qrs, r, t = position["qrs"], position["r"], position["t"]
    onset, offset = position["qrs_onset"], position["qrs_offset"]
    t_on, t_off = position["t_onset"], position["t_offset"]
    onset[r <= onset + 1] = np.nan
    offset[(offset >= t_on - 1) | (offset >= t - 1) | (offset <= qrs + 1) | (r >= offset - 1)] = np.nan
    t_off[t_off <= t + 1] = np.nan
    t_on[t_on >= t - 1] = np.nan
    previous = slice(0, count - 1)
    following = slice(1, count)
    offset[previous][(offset[previous] >= r[following]) | (offset[previous] >= qrs[following])] = np.nan
    t_off[previous][t_off[previous] >= qrs[following]] = np.nan



def _refine_marks(marks, transform, settings):
    """Split overlaps at the midpoint and refine each supplied mark once."""
    refined = marks.copy()
    blocks = transform.blocks
    start = 0
    for i, block in enumerate(blocks):
        stop = marks.size
        if i + 1 < len(blocks):
            boundary = (block.last + blocks[i + 1].first) // 2
            stop = np.searchsorted(marks, boundary, side="right")
        if stop == start:
            continue
        _, w = search_coefficients(transform.filters, block, block.coefficients)
        # Keep recording coordinates at the physical ends of the ECG.
        left = block.first if i == 0 else 0
        right = transform.ecg.size - block.last - 1 if i == len(blocks) - 1 else 0
        if left or right:
            w = np.pad(w, ((left, right), (0, 0)), constant_values=np.nan)
        offset = block.first - left
        refined[start:stop] = offset + _refine_qrs(
            marks[start:stop] - offset, w, transform.fs, settings
        )
        start = stop
    return refined


def _refine_qrs(marks, w, fs, settings):
    """Follow a pair of opposite scale-3 slopes down to a scale-1 crossing."""
    refined = marks.copy()
    half = floor(settings.half_window * fs + 0.5)
    span = ceil(settings.crossing_window * fs)
    radius = ceil(settings.link_half_window * fs)
    for i, mark in enumerate(marks):
        start = max(0, mark - half)
        peaks = start + modulus_maxima(w[start : mark + half + 1, 2], 1, 0, 0)
        if peaks.size < 2:
            continue
        main = peaks[np.argmax(abs(w[peaks, 2]))]
        partners = peaks[
            (np.sign(w[peaks, 2]) == -np.sign(w[main, 2])) & (abs(peaks - main) <= span)
        ]
        if not partners.size:
            continue
        partner = partners[np.argmax(abs(w[partners, 2]))]
        pair = sorted((main, partner))
        for j, center in enumerate(pair):
            polarity = np.sign(w[center, 2])
            for scale in (1, 0):
                start = max(0, center - radius)
                segment = w[start : center + radius + 1, scale]
                matches = modulus_maxima(segment, 1, 0, polarity)
                if matches.size:
                    center = start + matches[np.argmax(abs(segment[matches]))]
            pair[j] = center
        first, second = pair
        if first < second and np.isfinite(w[first, 0]):
            crossing = zero_crossing(w[first : first + span + 1, 0])
            if crossing is not None:
                refined[i] = first + crossing
    return refined


def _window_extrema(signal, start, end):
    """Find the strongest slope of each sign, using supported ends as fallback."""
    peaks = start + 1 + modulus_maxima(signal[start + 1 : end + 1], 1, 0, 0)
    ends = np.array([start, end])
    pair = []
    for sign in (1, -1):
        candidates = peaks[sign * signal[peaks] > 0]
        if not candidates.size:
            candidates = ends[sign * signal[ends] > 0]
        if not candidates.size:
            return None
        pair.append(candidates[np.argmax(abs(signal[candidates]))])
    return pair


def _crossing(w, start, end, scales, reverse=False):
    """Try scales in order and resolve equal magnitudes in search order."""
    for scale in scales:
        segment = w[start : end + 1, scale]
        offset = zero_crossing(segment[::-1] if reverse else segment)
        if offset is not None:
            return end - offset if reverse else start + offset
    return None


def _boundaries(signal, support, start, end, left, right, fs, settings, *, clip_offset):
    """Trace P or T boundaries outward from the outermost available slopes."""
    onset = offset = None
    span = settings.boundary_window * fs
    if left is not None:
        # Sample the clipped onset window from its fractional starting point.
        first = max(start, left - span)
        index = floor(first + 0.5)
        window = signal[index : index + floor(left - first) + 1]
        onset, _ = wave_boundary("onset", left, window, settings.onset_factor, support)
    if right is not None:
        stop = min(right + floor(span), signal.size - 1 if clip_offset else end)
        offset, _ = wave_boundary(
            "offset", right, signal[right : stop + 1], settings.offset_factor, support
        )
        if clip_offset and offset > end:
            offset = end
    return onset, offset


def _t_waves(position, beats, block, w, support, context, settings):
    """Set T windows from recent RR intervals, then try scales 4 and 5."""
    fs = context.fs
    marks = position["qrs"][:beats.stop].astype(int) - block.first
    if len(beats) > 1:
        rr = marks[beats.start + 1] - marks[beats.start]
    elif beats.start:
        rr = marks[-1] - marks[-2]
    else:
        rr = settings.isolated_rr * fs
    if not settings.min_initial_rr * fs <= rr <= settings.max_initial_rr * fs:
        rr = settings.min_initial_rr * fs

    margin = floor(settings.margin_before_next_qrs * fs + 0.5)
    for i in beats:
        mark = marks[i]
        if i > beats.start:
            previous = mark - marks[i - 1]
            if settings.min_rr_ratio * rr < previous < settings.max_rr_ratio * rr:
                weight = settings.rr_smoothing_factor
                rr = (1 - weight) * rr + weight * previous

        # Start after the main mark, S and the QRS offset when available.
        start = mark + floor(settings.min_delay_after_qrs * fs + 0.5)
        if np.isfinite(position["s"][i]):
            s = int(position["s"][i]) - block.first
            start = max(start, s + floor(settings.min_delay_after_s * fs + 0.5))
        if np.isfinite(position["qrs_offset"][i]):
            start = max(start, int(position["qrs_offset"][i]) - block.first + 1)
        start = min(start, len(w) - 1)

        delay = floor(rr * settings.window_end_factor + 0.5)
        next_mark = len(w) - 1
        if i + 1 < beats.stop:
            next_mark = marks[i + 1]
            gap = next_mark - mark
            if (rr <= settings.short_rr_limit * fs
                    and settings.min_rr_ratio * rr < gap < settings.max_rr_ratio * rr):
                delay = floor(settings.window_end_factor * settings.short_rr_limit * fs + 0.5)
            delay = min(delay, gap - min(floor(gap * settings.margin_rr_fraction + 0.5), margin))
        elif i:
            delay = min(delay, mark - marks[i - 1] - margin)
        end = min(mark + delay, len(w) - 1)
        if end - start < settings.min_window * fs:
            continue

        for scale in (context.primary_scale, context.fallback_scale):
            pair = _window_extrema(w[:, scale], start, end)
            if pair is None:
                continue
            reference = block.coefficients[mark : next_mark + 1, scale]
            threshold = settings.detection_fraction * np.sqrt(np.mean(reference ** 2))
            if max(abs(w[pair, scale])) <= threshold:
                continue
            peak, second, left, right = _t_peaks(w, scale, start, end, pair, context, settings)
            onset, offset = _boundaries(
                w[:, scale], support[:, scale], start, end, left, right, fs, settings,
                clip_offset=True,
            )
            for field, value in zip(("t_onset", "t", "t_prime", "t_offset"), (onset, peak, second, offset)):
                if value is not None:
                    position[field][i] = block.first + value
            break



def _t_peaks(w, scale, start, end, pair, context, settings):
    """Select the secondary slopes and locate monophasic or biphasic T peaks."""
    signal = w[:, scale]
    positive, negative = pair
    dominant_positive = abs(signal[positive]) >= abs(signal[negative])
    main = positive if dominant_positive else negative
    opposite = -1 if dominant_positive else 1

    # Keep the nearest opposite slope on each side, including window ends.
    earlier = modulus_maxima(signal[start + 1 : main], 1, 0, opposite)
    later = modulus_maxima(signal[main + 1 : end + 1], 1, 0, opposite)
    before = start + 1 + earlier[-1] if earlier.size else None
    after = main + 1 + later[0] if later.size else None
    if before is None and main != start and opposite * signal[start] > 0:
        before = start
    if after is None and main != end and opposite * signal[end] > 0:
        after = end

    minimum = settings.secondary_peak_fraction * abs(signal[main])
    separation = settings.max_peak_separation * context.fs
    use_before = before is not None and abs(signal[before]) >= minimum and main - before <= separation
    use_after = after is not None and abs(signal[after]) >= minimum and after - main <= separation
    if use_before and use_after:
        # A biphasic T needs a sufficiently strong weaker slope.
        if abs(signal[before]) >= abs(signal[after]):
            use_after = abs(signal[after]) >= minimum * settings.biphasic_factor
        else:
            use_before = abs(signal[before]) >= minimum * settings.biphasic_factor

    fallback = scale == context.fallback_scale
    scales = (context.crossing_scale, context.fallback_crossing_scale)
    peak = second = left = right = None
    if not use_before and not use_after:
        if before is not None and main - before > 2:
            if dominant_positive:
                scales = (context.crossing_scale, scale) if fallback else (context.crossing_scale,)
            peak = _crossing(w, before, main, scales, reverse=True)
            right = main
        elif before is None:
            peak = adjacent_extremum("before", signal[start : main + 1], main)
            if peak is not None:
                right = positive if fallback and not dominant_positive else main
    elif use_before and use_after:
        if main - before > 2:
            peak = _crossing(w, before, main, scales, reverse=True)
            left = before
        if after - main > 2:
            second = _crossing(w, main, after, scales, reverse=True)
            right = after
    else:
        first, last = (before, main) if use_before else (main, after)
        if last - first > 2:
            peak = _crossing(w, first, last, scales)
            left, right = first, last
    return peak, second, left, right


def _p_waves(position, beats, block, w, support, context, settings, last_annotation):
    """Search before QRS onset, respecting the preceding beat's annotations."""
    fs = context.fs
    marks = position["qrs"][:beats.stop].astype(int) - block.first
    margin = settings.margin_before_qrs * fs
    for i in beats:
        mark = marks[i]
        anchor = position["qrs_onset"][i] - block.first
        if not anchor < mark:
            anchor = mark - margin

        lookback = floor(settings.window_lookback * fs + 0.5)
        if i >= 2:
            for field in ("t_offset", "t", "qrs_offset", "qrs"):
                previous = position[field][i - 1] - block.first
                if np.isfinite(previous):
                    distance = anchor - previous
                    if field == "qrs":
                        distance = floor(distance + 0.5)
                    lookback = min(lookback, distance)
                    break
        start = max(0, floor(anchor - lookback + 1 + 0.5))
        if i == beats.start and last_annotation >= block.first:
            start = max(start, int(last_annotation) - block.first + 1)
        end = max(0, floor(anchor - floor(margin + 0.5) + 1 + 0.5))
        if end - start < settings.min_window * fs:
            continue

        for scale in (context.primary_scale, context.fallback_scale):
            signal = w[:, scale]
            pair = _window_extrema(signal, start, end)
            if pair is None or abs(pair[0] - pair[1]) >= settings.max_peak_separation * fs:
                continue
            # The first mark uses the absolute mean. Later marks use the preceding RR's RMS.
            reference = block.coefficients[:, scale]
            if i == beats.start:
                amplitude = abs(np.mean(reference[: mark + 1]))
            else:
                amplitude = np.sqrt(np.mean(reference[marks[i - 1] : mark + 1] ** 2))
            if min(abs(signal[pair])) <= settings.detection_fraction * amplitude:
                continue

            peak, second, left, right = _p_peaks(w, scale, start, end, pair, settings)
            onset, offset = _boundaries(
                signal, support[:, scale], start, end, left, right, fs, settings,
                clip_offset=False,
            )
            if peak is None or onset is None or offset is None:
                onset = peak = offset = None
            for field, value in zip(("p_onset", "p", "p_prime", "p_offset"), (onset, peak, second, offset)):
                if value is not None:
                    position[field][i] = block.first + value
            break


def _p_peaks(w, scale, start, end, pair, settings):
    """Look for a third slope on the other side of the dominant P slope."""
    signal = w[:, scale]
    positive, negative = pair
    if abs(signal[positive]) > abs(signal[negative]):
        main, partner, sign = positive, negative, -1
    else:
        main, partner, sign = negative, positive, 1
    lo, hi = (start, main) if main < partner else (main, end)
    candidates = lo + 1 + modulus_maxima(signal[lo + 1 : hi + 1], 1, 0, sign)
    slopes = sorted(pair)
    if candidates.size:
        extra = candidates[np.argmax(abs(signal[candidates]))]
        if abs(signal[extra]) >= settings.secondary_peak_fraction * abs(signal[main]):
            slopes = sorted([*slopes, extra])

    peak = second = left = right = None
    if slopes[1] - slopes[0] > 2:
        peak = _crossing(w, slopes[0], slopes[1], (scale,))
        left = slopes[0]
        if len(slopes) == 2:
            right = slopes[1]
    if len(slopes) == 3 and slopes[2] - slopes[1] > 2:
        second = _crossing(w, slopes[1], slopes[2], (scale,))
        right = slopes[2]
    return peak, second, left, right
