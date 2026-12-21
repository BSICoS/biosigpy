"""Wavelet-based ECG beat detection and morphological R-wave location."""

from collections.abc import Mapping
from math import ceil, floor
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from biosigpy.ecg._delineate_qrs import delineate_qrs
from biosigpy.ecg._wavelet_search import adjacent_extremum, modulus_maxima, zero_crossing
from biosigpy.ecg._wavelets import (
    Wavelets,
    prepare_wavelets,
    search_coefficients,
    wavelet_block,
)
from biosigpy.ecg.waveletbank import WaveletBank
from biosigpy.ecg.waveletparams import WaveletParams, waveletparams


__all__ = ["WaveDetResult", "wavedet"]


class WaveDetResult(NamedTuple):
    """Beat-aligned times in seconds and an optional reusable transform.

    Attributes
    ----------
    r_wave_times : numpy.ndarray
        Morphological R times, with NaN for beats without an identifiable R.
    qrs_times : numpy.ndarray
        Principal wavelet mark of every accepted QRS, including QS complexes.
    wavelets : Wavelets or None
        Aligned coefficients for this ECG if requested, otherwise None.
    """

    r_wave_times: np.ndarray
    qrs_times: np.ndarray
    wavelets: Wavelets | None


def wavedet(
    ecg: ArrayLike,
    sampling_frequency: float,
    *,
    filter_bank: WaveletBank | None = None,
    params: WaveletParams | Mapping[str, Mapping[str, object]] | None = None,
    return_wavelets: bool = False,
) -> WaveDetResult:
    """Detect ECG beats and locate the morphological R wave.

    Parameters
    ----------
    ecg : array_like
        Finite, uniformly sampled single-lead ECG.
    sampling_frequency : float
        Positive finite sampling frequency in Hz.
    filter_bank : WaveletBank, optional
        Filters prepared by waveletbank for this sampling frequency. The
        same filters can be used on different recordings at that frequency.
    params : WaveletParams or mapping, optional
        Complete settings or grouped overrides accepted by waveletparams.
    return_wavelets : bool, optional
        Retain all five aligned scales for reuse on this ECG. By default
        each excerpt is processed separately and its coefficients released.

    Returns
    -------
    WaveDetResult
        Times in seconds from the first ECG sample. The principal mark may
        fall on R, S or R prime. Use qrs_times for subsequent delineation
        so beats without an identifiable R wave are included.

    Examples
    --------
    >>> ecg = np.zeros(1025)
    >>> ecg[512] = 1
    >>> result = wavedet(ecg, 256, return_wavelets=True)
    >>> result.qrs_times.tolist()
    [2.0]
    """
    if not isinstance(return_wavelets, (bool, np.bool_)):
        raise TypeError("return_wavelets must be boolean")
    settings = waveletparams(params)
    wavelets, context = prepare_wavelets(
        ecg, sampling_frequency, return_wavelets, filter_bank=filter_bank
    )
    fs = context.fs

    # Carry the last QRS and refractory period across overlapping excerpts.
    refractory = settings.detection.refractory_period
    last_qrs = last_annotation = previous_end = 0
    qrs_samples, r_samples = [], []
    for block in wavelets.blocks:
        coefficients = block.coefficients
        if coefficients is None:
            coefficients = wavelet_block(wavelets.ecg, wavelets.filters, block)

        # Include zero padding in the RMS but exclude it from peak searches.
        rms = np.sqrt(np.mean(coefficients[:, :4] ** 2, axis=0))
        support, w = search_coefficients(wavelets.filters, block, coefficients)
        first = max(ceil(fs * context.initial_exclusion) - 1, previous_end - block.first - ceil(fs))
        previous_end = block.last
        marks, refractory = _detect_block(
            w, first, rms, fs, settings, refractory, last_qrs - block.first
        )

        # The overlap provides P and T context at the excerpt edges.
        if marks.size and marks[0] + 1 <= context.pre_beat_context * fs:
            marks = marks[1:]
        marks = marks[marks + block.first > last_qrs + refractory * fs]
        if marks.size and marks[0] + block.first <= last_annotation:
            marks = marks[1:]
        if marks.size and block.last - block.first - marks[-1] < context.post_beat_context * fs:
            marks = marks[:-1]
        if not marks.size:
            continue

        # Distinguish R from S or R prime at the main mark.
        position = {
            field: np.full(marks.size, np.nan)
            for field in ("qrs_onset", "q", "r", "s", "r_prime", "qrs_offset")
        }
        position["qrs"] = marks + block.first
        last_beat, last_annotation = delineate_qrs(
            position, range(marks.size), block.first, w, support, fs, settings.qrs, last_annotation
        )
        if last_beat >= 0:
            offset = position["qrs_offset"][last_beat]
            last_annotation = offset if np.isfinite(offset) else position["qrs"][last_beat]
        last_qrs = position["qrs"][-1]
        qrs_samples.extend(position["qrs"])
        r_samples.extend(position["r"])

    return WaveDetResult(
        np.asarray(r_samples) / fs,
        np.asarray(qrs_samples) / fs,
        wavelets if return_wavelets else None,
    )


def _detect_block(w, first, rms, fs, params, refractory, last_qrs):
    """Detect and recover candidates in excerpt samples."""
    detection, recovery = params.detection, params.searchback
    thresholds = rms * detection.thresholds
    peaks = modulus_maxima(w[:, 3], first, thresholds[3], 0)
    if not peaks.size:
        return peaks, refractory

    marks, regularity = _candidates(w, peaks, thresholds, fs, params, refractory)
    if marks.size and abs(marks[0] - last_qrs) < refractory * fs:
        marks = marks[1:]

    # Use the same excerpt RMS in every gap, with lower recovery thresholds.
    search_thresholds = rms * recovery.thresholds

    def search_back(start, stop):
        segment = w[start:stop]
        peaks = modulus_maxima(segment[:, 3], 1, search_thresholds[3], 0)
        recovered, _ = _candidates(
            segment, peaks, search_thresholds, fs, params, refractory, regularity
        )
        return recovered + start

    recovered = []
    if marks.size > 1:
        rr = np.diff(marks, prepend=last_qrs)
        rr[0] = max(rr[0], marks[0] + 1)
        median_rr = np.empty(rr.size)
        median_rr[:2] = rr[0], (rr[0] + rr[1]) / 2
        if rr.size > 2:
            median_rr[2:] = np.median([rr[:-2], rr[1:-1], rr[2:]], axis=0)
        gaps = np.flatnonzero(
            ((rr[1:] > recovery.rr_ratio * median_rr[:-1]) & (rr[:-1] > recovery.min_previous_rr * fs))
            | (rr[1:] > recovery.max_rr * fs)
        )

        # Optional refractory adaptation for fast rhythms.
        if detection.refractory_reduction > 0 and refractory > detection.adaptation_threshold:
            while np.mean(median_rr < refractory * fs * detection.fast_rr_ratio) > detection.fast_rr_fraction:
                refractory *= detection.refractory_reduction

        margin = ceil(refractory * fs)
        for i in gaps:
            start, stop = marks[i] + margin, marks[i + 1] - margin + 1
            if stop - start > recovery.min_window * fs:
                recovered.append(search_back(start, stop))
    elif marks.size == 1:
        if marks[0] + 1 > max(2, ceil(refractory * fs)):
            recovered.append(search_back(0, marks[0] - ceil(refractory * fs) + 1))
    else:
        recovered.append(search_back(0, len(w)))

    marks = np.sort(np.concatenate([marks, *recovered]))
    if marks.size:
        # Only the most recent median RR sets the trailing gap threshold.
        latest_rr = np.median(np.diff(marks, prepend=last_qrs)[-3:]) if marks.size > 1 else 1
        start = marks[-1] + ceil(refractory * fs)
        if (
            len(w) - 1 - marks[-1] > recovery.final_gap_ratio * latest_rr
            and len(w) - start > recovery.min_window * fs
        ):
            marks = np.concatenate((marks, search_back(start, len(w))))
    return marks, refractory



def _candidates(w, peaks, thresholds, fs, params, refractory, regularity=None):
    """Follow maxima lines and pair opposite slopes in either detection pass."""
    detection = params.detection
    recovering = regularity is not None
    settings = params.searchback if recovering else detection
    radius = ceil(fs * detection.link_half_window)

    # Each column follows one candidate from scale 4 down to scale 1.
    lines = np.full((4, peaks.size), -1, dtype=int)
    lines[3] = peaks
    polarity = np.sign(w[peaks, 3])
    for scale in (2, 1, 0):
        for i, center in enumerate(lines[scale + 1]):
            start = center - radius
            segment = w[max(0, start) : center + radius + 1, scale]
            matches = modulus_maxima(segment, 1, thresholds[scale], polarity[i])
            if not matches.size:
                continue
            # Initial detection uses the nominal start, recovery the clipped start.
            matches += max(0, start) if recovering else start
            if matches.size == 1:
                lines[scale, i] = matches[0]
                continue
            heights = np.abs(w[matches, scale])
            strongest = np.argmax(heights)
            if recovering and np.count_nonzero(
                heights[strongest] / heights < settings.peak_ratio
            ) != 1:
                strongest = np.argmin(np.abs(matches - center))
            lines[scale, i] = matches[strongest]
        keep = lines[scale] >= 0
        lines, polarity = lines[:, keep], polarity[keep]

    # Reject weak maxima lines using their log magnitude at scale 3.
    log_magnitude = np.log(np.abs(w[lines[2], 2]))
    if not recovering:
        regularity = detection.max_log_threshold
        if log_magnitude.size:
            regularity = min(regularity, log_magnitude.mean() - detection.log_margin)
    cutoff = regularity - settings.log_margin if recovering else regularity
    keep = log_magnitude > cutoff
    lines, polarity = lines[:, keep], polarity[keep]

    isolation = ceil(detection.isolation_window * fs)
    pair_limit = ceil(detection.pair_window * fs)
    lines, polarity = _remove_isolated(lines, polarity, isolation, recovering)
    lines, polarity = _remove_redundant(
        w[:, 2], lines, polarity, pair_limit,
        settings.redundancy_window_factor, detection.redundancy_peak_ratio,
    )
    lines, polarity = _remove_isolated(lines, polarity, pair_limit if recovering else isolation)

    # Search-back requires a nearby scale-2 extremum on both sides.
    radius = floor(detection.adjacent_peak_window * fs + 0.5)
    keep = np.zeros(polarity.size, dtype=bool)
    for i, center in enumerate(lines[1]):
        before = adjacent_extremum("before", w[max(0, center - radius) : center + 1, 1], center)
        after = adjacent_extremum("after", w[center : center + radius + 1, 1], center)
        if recovering:
            keep[i] = before is not None and after is not None
        else:
            keep[i] = before is not None or after is not None

    samples, amplitudes = _pair_slopes(
        w[:, 0], lines[0, keep], polarity[keep], pair_limit, ceil(detection.crossing_window * fs)
    )
    # Compare original adjacent pairs. Equal amplitudes discard the earlier beat.
    close = np.flatnonzero(np.diff(samples) < ceil(refractory * fs))
    weaker = close + (amplitudes[close] > amplitudes[close + 1])
    return np.delete(samples, weaker), regularity


def _remove_isolated(lines, polarity, limit, check_edges=False):
    """Discard lines without a close neighbour on either side."""
    if polarity.size < 2:
        return lines[:, :0], polarity[:0]
    gaps = np.diff(lines[0]) > limit
    isolated = np.r_[check_edges and gaps[0], gaps[:-1] & gaps[1:], check_edges and gaps[-1]]
    return lines[:, ~isolated], polarity[~isolated]


def _remove_redundant(detail, lines, polarity, pair_limit, window_factor, peak_ratio):
    """Resolve competing maxima using their scale-3 heights and distances."""
    redundant = np.zeros(polarity.size, dtype=bool)
    positive = polarity > 0
    for i in np.flatnonzero(positive):
        if redundant[i]:
            continue
        nearby = np.abs(lines[2] - lines[2, i]) < window_factor * pair_limit
        neighbours = np.flatnonzero(nearby & positive)
        if neighbours.size > 1:
            heights = np.abs(detail[lines[2, neighbours]])
            redundant[np.delete(neighbours, np.argmax(heights))] = True
    lines, polarity = lines[:, ~redundant], polarity[~redundant]

    # Prefer a clearly dominant opposite slope, otherwise the nearest one.
    for sign in (1, -1):
        redundant = np.zeros(polarity.size, dtype=bool)
        for i in np.flatnonzero(polarity == sign):
            distances = np.abs(lines[2] - lines[2, i])
            neighbours = np.flatnonzero((distances < pair_limit) & (polarity == -sign))
            if neighbours.size > 1:
                distance = distances[neighbours]
                ratios = np.abs(detail[lines[2, neighbours]]) / distance
                best = np.argmax(ratios)
                if not np.all(ratios[best] / np.delete(ratios, best) > peak_ratio):
                    best = np.argmin(distance)
                redundant[np.delete(neighbours, best)] = True
        lines, polarity = lines[:, ~redundant], polarity[~redundant]
    return lines, polarity


def _pair_slopes(detail, peaks, polarity, pair_limit, crossing_window):
    """Pair each positive slope with its nearest adjacent negative slope."""
    samples, amplitudes = [], []
    for i in np.flatnonzero(polarity > 0):
        before = i > 0 and polarity[i - 1] < 0
        after = i + 1 < peaks.size and polarity[i + 1] < 0
        if after and (not before or peaks[i + 1] - peaks[i] < peaks[i] - peaks[i - 1]):
            left = i
        elif before:
            left = i - 1
        else:
            continue
        first, second = peaks[left : left + 2]
        if i in (0, peaks.size - 1) and second - first >= pair_limit:
            continue
        offset = zero_crossing(detail[first : first + crossing_window + 1])
        if offset is not None:
            samples.append(first + offset)
            amplitudes.append(abs(detail[first] - detail[second]))
    return np.asarray(samples, dtype=int), np.asarray(amplitudes)
