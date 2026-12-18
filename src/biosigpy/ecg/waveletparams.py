"""Settings for wavelet-based ECG detection and delineation."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from math import log, ulp

import numpy as np

from biosigpy.tools._validation import as_real_vector


__all__ = ["WaveletParams", "waveletparams"]


@dataclass(slots=True)
class _Detection:
    """Initial QRS detection."""

    link_half_window: float = 0.025  # Search radius for linking same-sign slopes across scales.
    crossing_window: float = 0.125  # Maximum delay from the earlier slope to the scale-1 crossing.
    # Initial RMS multipliers for scales 1 to 4.
    thresholds: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 1])
    # Dominance ratio for magnitude per sample of separation in both passes.
    redundancy_peak_ratio: float = 1.2
    max_log_threshold: float = 5 + log(5)  # Upper bound on the scale-3 log-magnitude threshold.
    log_margin: float = 0.5  # Margin below the mean log magnitude at scale 3.
    isolation_window: float = 0.15  # Separation used to reject isolated maxima lines.
    pair_window: float = 0.12  # Distance limit for pairing opposite slopes at the edges.
    redundancy_window_factor: float = 1.5  # Positive-line pruning radius in multiples of the pair window.
    adjacent_peak_window: float = 0.1  # Search radius for nearby scale-2 extrema.
    refractory_period: float = 0.275  # Minimum spacing for adjacent candidates before adaptation.
    # Multiply the period by this value repeatedly for fast rhythms. Zero disables adaptation.
    refractory_reduction: float = 0
    adaptation_threshold: float = 0.25  # Only start shortening a refractory period above this value.
    fast_rr_ratio: float = 4 / 3  # Count RR medians below this multiple of the refractory period as short.
    fast_rr_fraction: float = 0.6  # Short RR fraction that must be exceeded for adaptation.


@dataclass(slots=True)
class _SearchBack:
    """Search for missed beats."""

    # Independent RMS multipliers for scales 1 to 4 when recovering missed beats.
    thresholds: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    peak_ratio: float = 1.2  # Required magnitude ratio to follow the strongest peak instead of the nearest.
    log_margin: float = 0.5  # Extra margin below the initial log threshold.
    redundancy_window_factor: float = 2  # Positive-line pruning radius in multiples of the pair window.
    min_previous_rr: float = 0.3  # Minimum previous RR to enable the relative gap test.
    rr_ratio: float = 1.5  # Relative gap limit in multiples of the preceding median RR.
    max_rr: float = 1.5  # Absolute RR limit for repeating detection.
    min_window: float = 0.1  # Minimum usable gap after excluding refractory periods on both sides.
    final_gap_ratio: float = 2  # Trailing gap limit in multiples of the median RR.


@dataclass(slots=True)
class _Refinement:
    """Refine supplied QRS marks."""

    half_window: float = 0.12  # Radius around a supplied mark for finding the main scale-3 slope.
    link_half_window: float = 0.025  # Radius for following slopes from scale 3 to scale 1.
    crossing_window: float = 0.125  # Maximum slope spacing and delay to the refined scale-1 crossing.


@dataclass(slots=True)
class _Qrs:
    """QRS morphology and boundaries."""

    half_window: float = 0.1  # Radius for the main slopes and scale-2 reference magnitude.
    pre_peak_window: float = 0.07  # Look before the leading slope for a same-sign notch.
    post_peak_window: float = 0.13  # Look after the trailing slope for a same-sign notch.
    # Look before the leading slope for an opposite slope when signs match.
    pre_opposite_window: float = 0.07
    # Look after the trailing slope for an opposite slope when signs match.
    post_opposite_window: float = 0.1
    pre_crossing_window: float = 0.08  # Search backwards from the leading slope for a crossing.
    post_crossing_window: float = 0.13  # Search forwards from the trailing slope for a crossing.
    pre_slope_window: float = 0.08  # Search backwards from a crossing for a supporting slope.
    post_slope_window: float = 0.08  # Search forwards from a crossing for a supporting slope.
    pre_notch_window: float = 0.08  # Search backwards for a notch on the preceding deflection.
    post_notch_window: float = 0.1  # Search forwards for a notch on the following deflection.
    # Search backwards from the preceding slope for another crossing.
    second_pre_crossing_window: float = 0.08
    # Search forwards from the following slope for another crossing.
    second_post_crossing_window: float = 0.13
    max_pre_delay: float = 0.16  # Maximum delay from an isolated preceding crossing to the main mark.
    max_post_delay: float = 0.16  # Maximum delay from the main mark to an isolated following crossing.
    max_pre_spacing: float = 0.16  # Maximum spacing between preceding crossings.
    max_post_spacing: float = 0.16  # Maximum spacing between following crossings.
    notch_fraction: float = 0.2  # Same-sign notch threshold relative to the largest slope.
    pre_fraction: float = 0.06  # Relative threshold for the preceding deflection.
    post_fraction: float = 0.09  # Relative threshold for the following deflection.
    outer_pre_fraction: float = 0.15  # Relative threshold for a second preceding deflection or notch.
    outer_post_fraction: float = 0.18  # Relative threshold for a second following deflection or notch.
    onset_window: float = 0.08  # Search backwards from the first outer slope for onset.
    offset_window: float = 0.08  # Search forwards from the last outer slope for offset.
    q_onset_factor: float = 15  # Slope divisor for Q onset.
    r_onset_factor: float = 20  # Slope divisor for onset when R or S is first.
    r_offset_factor: float = 14  # Slope divisor for R or R prime offset.
    s_offset_factor: float = 8  # Slope divisor for S offset.
    max_onset_delay: float = 0.12  # Maximum onset lead relative to the main QRS mark.
    max_qdelay: float = 0.05  # Maximum delay from onset to Q.
    max_rdelay: float = 0.08  # Maximum delay from onset to R.
    max_offset_from_qrs: float = 0.12  # Maximum delay from the main mark to offset when R prime is last.
    max_offset_from_rprime: float = 0.12  # Maximum delay from R prime to offset.
    max_offset_from_qrs_for_s: float = 0.27  # Maximum delay from the main mark to offset when S is last.
    max_offset_from_s: float = 0.15  # Maximum delay from S to offset.


@dataclass(slots=True)
class _PWave:
    """P-wave delineation."""

    detection_fraction: float = 0.02  # Both slopes must exceed this multiple of the P reference amplitude.
    secondary_peak_fraction: float = 1 / 8  # Minimum relative magnitude of an additional P slope.
    window_lookback: float = 0.34  # Maximum lookback before QRS onset.
    margin_before_qrs: float = 0.05  # End margin before QRS onset and fallback onset lead.
    min_window: float = 0.1  # Minimum usable P search duration.
    max_peak_separation: float = 0.11  # Upper limit on the spacing between opposite P slopes.
    onset_factor: float = 2  # Slope divisor for P onset.
    offset_factor: float = 1.1  # Slope divisor for P offset.
    boundary_window: float = 0.1  # Search span from each outer P slope.


@dataclass(slots=True)
class _TWave:
    """T-wave delineation."""

    detection_fraction: float = 0.25  # At least one slope must exceed this multiple of the T reference RMS.
    secondary_peak_fraction: float = 1 / 8  # Minimum relative magnitude of an additional T slope.
    biphasic_factor: float = 2.5  # Extra multiplier for the weaker slope in a biphasic T.
    isolated_rr: float = 1  # Initial estimate when no RR is available.
    # Reference duration for the upper T search limit at short regular RR intervals.
    short_rr_limit: float = 1
    min_initial_rr: float = 0.5  # Lower initial RR limit and replacement for an out-of-range estimate.
    max_initial_rr: float = 1.5  # Upper initial RR limit.
    min_rr_ratio: float = 0.5  # Lower relative RR limit for updating the estimate.
    max_rr_ratio: float = 1.5  # Upper relative RR limit for updating the estimate.
    rr_smoothing_factor: float = 0.2  # Weight of the new RR in the exponential average.
    min_delay_after_qrs: float = 0.1  # Earliest search time after the main QRS mark.
    min_delay_after_s: float = 0.05  # Earliest search time after S.
    margin_before_next_qrs: float = 0.24  # Maximum margin before the next QRS.
    margin_rr_fraction: float = 0.4  # Fraction of the next RR reserved before the next QRS.
    window_end_factor: float = 0.6  # Scale the RR duration used to set the end of the T search.
    min_window: float = 0.1  # Minimum usable T search duration.
    max_peak_separation: float = 0.2  # Maximum spacing from the dominant T slope to a neighboring slope.
    onset_factor: float = 4  # Slope divisor for T onset.
    offset_factor: float = 2.5  # Slope divisor for T offset.
    boundary_window: float = 0.12  # Search span from each outer T slope.


@dataclass(slots=True)
class WaveletParams:
    """Editable ECG wavelet settings. All time settings are in seconds.

    Attributes
    ----------
    detection : _Detection
        QRS slope linking, pruning and refractory period.
    searchback : _SearchBack
        Recovery of missed beats.
    refinement : _Refinement
        Alignment of supplied beat times.
    qrs : _Qrs
        QRS morphology and boundaries.
    p : _PWave
        P-wave search and boundaries.
    t : _TWave
        T-wave search and boundaries.
    """

    detection: _Detection = field(default_factory=_Detection)
    searchback: _SearchBack = field(default_factory=_SearchBack)
    refinement: _Refinement = field(default_factory=_Refinement)
    qrs: _Qrs = field(default_factory=_Qrs)
    p: _PWave = field(default_factory=_PWave)
    t: _TWave = field(default_factory=_TWave)


def waveletparams(
    overrides: Mapping[str, Mapping[str, object]] | WaveletParams | None = None,
) -> WaveletParams:
    """Get or customize ECG wavelet detection and delineation settings.

    Parameters
    ----------
    overrides : mapping or WaveletParams, optional
        Grouped settings to override. Group and field names are case-sensitive.
        Omitted fields keep their defaults. Thresholds are four positive RMS
        multipliers in order from scale 1 to scale 4.

    Returns
    -------
    WaveletParams
        A fresh configuration. Pass an edited configuration back to this
        function to validate all fields and obtain an independent copy.

    Examples
    --------
    >>> params = waveletparams()
    >>> params.detection.refractory_period = 0.2
    >>> params.t.detection_fraction = 0.3
    >>> waveletparams({"detection": {"refractory_period": 0.2}}).detection.refractory_period
    0.2
    """
    params = WaveletParams()
    if overrides is None:
        return params
    if isinstance(overrides, WaveletParams):
        overrides = asdict(overrides)
    if not isinstance(overrides, Mapping):
        raise TypeError("overrides must be a grouped mapping or WaveletParams")

    # Merge only known fields. Validate coupled windows after both are set.
    groups = {item.name for item in fields(params)}
    for group, settings in overrides.items():
        if group not in groups:
            raise ValueError(f"Unknown parameter group {group!r}")
        if not isinstance(settings, Mapping):
            raise TypeError(f"{group} must be a mapping")
        target = getattr(params, group)
        known_fields = {item.name for item in fields(target)}
        for name, value in settings.items():
            if name not in known_fields:
                raise ValueError(f"Unknown parameter {group}.{name}")
            setattr(target, name, _validate_setting(group, name, value))

    p, t = params.p, params.t
    if p.window_lookback + ulp(p.window_lookback) < p.margin_before_qrs + p.min_window:
        raise ValueError("The nominal P window must span at least p.min_window")
    if t.min_initial_rr > t.max_initial_rr or t.min_rr_ratio >= t.max_rr_ratio:
        raise ValueError("Check the initial and relative RR limits")
    return params


def _validate_setting(group: str, name: str, value: object) -> float | list[float]:
    """Normalize a finite scalar or a vector of four RMS multipliers."""
    key = f"{group}.{name}"
    if name == "thresholds":
        vector = as_real_vector(value, name=key)
        if vector.size != 4 or not np.all(np.isfinite(vector) & (vector > 0)):
            raise ValueError(f"{key} must contain four finite positive values")
        return vector.tolist()

    scalar = np.asarray(value)
    if scalar.ndim != 0 or scalar.dtype.kind not in "iuf":
        raise TypeError(f"{key} must be a real numeric scalar")
    number = float(scalar)
    if not np.isfinite(number):
        raise ValueError(f"{key} must be finite")

    if name == "max_log_threshold":
        return number
    if name == "refractory_reduction":
        valid = 0 <= number < 1
    elif name in {
        "fast_rr_fraction", "notch_fraction", "pre_fraction", "post_fraction",
        "outer_pre_fraction", "outer_post_fraction", "secondary_peak_fraction",
        "rr_smoothing_factor", "margin_rr_fraction",
    }:
        valid = 0 <= number <= 1
    elif name in {
        "log_margin", "min_previous_rr", "detection_fraction", "margin_before_qrs",
        "min_delay_after_qrs", "min_delay_after_s", "margin_before_next_qrs",
    }:
        valid = number >= 0
    elif name in {"redundancy_peak_ratio", "peak_ratio"}:
        valid = number > 1
    elif name in {
        "q_onset_factor", "r_onset_factor", "r_offset_factor", "s_offset_factor",
        "onset_factor", "offset_factor",
    }:
        valid = number >= 1
    else:
        valid = number > 0
    if not valid:
        raise ValueError(f"Invalid value for {key}: {number}")
    return number
