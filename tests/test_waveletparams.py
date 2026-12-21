"""Conformance and override validation for ecg.waveletparams."""

from dataclasses import asdict

import numpy as np
import pytest

from biosigpy.ecg import waveletparams
from conformance import assert_expected_outputs, case_id, cases_for_specification


@pytest.mark.parametrize(
    "case_definition",
    cases_for_specification("ecg.waveletparams"),
    ids=case_id,
)
def test_conformance(case_definition: dict[str, object]) -> None:
    outputs = {
        f"{group}_{name}": value
        for group, settings in asdict(waveletparams()).items()
        for name, value in settings.items()
    }
    assert len(outputs) == len(case_definition["expected_outputs"])
    assert_expected_outputs(outputs, case_definition)


def test_independent_settings() -> None:
    partial = {
        "qrs": {"max_offset_from_rprime": 0.05},
        "p": {"secondary_peak_fraction": 0.2},
        "detection": {"thresholds": np.array([[1, 1, 1, 0.5]]).T},
    }
    expected = waveletparams()
    expected.qrs.max_offset_from_rprime = 0.05
    expected.p.secondary_peak_fraction = 0.2
    expected.detection.thresholds = [1, 1, 1, 0.5]
    assert waveletparams(partial) == expected

    copy = waveletparams(expected)
    assert copy == expected
    copy.detection.thresholds[0] = 2
    assert expected.detection.thresholds[0] == 1
    assert waveletparams().detection.thresholds[0] == 0.5
    assert waveletparams({}) == waveletparams()


def test_coupled_limits_after_merge() -> None:
    params = waveletparams({
        "p": {"window_lookback": 0.15, "margin_before_qrs": 0.05, "min_window": 0.1},
        "t": {"min_initial_rr": 2, "max_initial_rr": 2},
    })
    assert params.p.window_lookback == 0.15
    params.t.min_rr_ratio = params.t.max_rr_ratio
    with pytest.raises(ValueError, match="RR"):
        waveletparams(params)


@pytest.mark.parametrize(
    "overrides",
    [
        [], {"state": {}}, {"qrs": 1}, {"qrs": {"half_windw": 0.12}},
        {"detection": {"thresholds": [1, 1, 1]}},
        {"searchback": {"thresholds": [1, 1, 1, 0]}},
        {"detection": {"refractory_reduction": 1}},
        {"detection": {"refractory_period": True}},
        {"detection": {"max_log_threshold": np.nan}},
        {"searchback": {"peak_ratio": 1}},
        {"refinement": {"half_window": 0}},
        {"qrs": {"notch_fraction": 1.1}},
        {"p": {"window_lookback": 0.12}},
        {"p": {"offset_factor": 0.9}},
        {"t": {"min_initial_rr": 2}},
        {"t": {"min_delay_after_s": -0.1}},
    ],
)
def test_invalid_settings(overrides) -> None:
    with pytest.raises((TypeError, ValueError)):
        waveletparams(overrides)
