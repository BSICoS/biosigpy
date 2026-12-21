"""Shared cases and Python API checks for ecg.wavedet."""

import numpy as np
import pytest

from biosigpy.ecg import wavedet, waveletbank, waveletparams
from conformance import (
    assert_expected_outputs,
    case_id,
    cases_for_specification,
    load_fixture_column,
    load_input,
)


@pytest.mark.parametrize(
    "case_definition", cases_for_specification("ecg.wavedet"), ids=case_id
)
def test_conformance(case_definition):
    result = wavedet(
        load_input(case_definition, "ecg"),
        load_input(case_definition, "sampling_frequency"),
        **case_definition["parameters"],
    )
    assert result.wavelets is None
    assert result.qrs_times.ndim == 1
    assert result.qrs_times.shape == result.r_wave_times.shape
    assert_expected_outputs(result._asdict(), case_definition)


def test_search_back_recovers_weak_qrs():
    fs = 256
    ecg = load_fixture_column("ecg.medicom_mtd.ecg_respiration", "signal_table", "ecg")[:10 * fs]
    time = np.arange(ecg.size) / fs
    weak_beat = 1426 / fs
    # Reduce the eighth QRS to 40% amplitude, tapering into the surrounding ECG.
    taper = np.clip((0.22 - abs(time - weak_beat)) / 0.07, 0, 1)
    qrs = wavedet(ecg * (1 - 0.6 * taper), fs).qrs_times
    np.testing.assert_array_equal(qrs[abs(qrs - weak_beat) < 0.25], [weak_beat])


@pytest.mark.parametrize("fs", [250, 256, 257.5])
def test_reuse_across_excerpts(fs):
    ecg = load_fixture_column("ecg.medicom_mtd.ecg_respiration", "signal_table", "ecg")
    ecg = np.tile(ecg, 3)
    direct = wavedet(ecg, fs)
    result = wavedet(
        ecg, fs, filter_bank=waveletbank(fs), params=waveletparams(), return_wavelets=True
    )
    assert len(result.wavelets.blocks) == 2
    assert all(block.coefficients is not None for block in result.wavelets.blocks)
    assert np.all(np.diff(result.qrs_times) > 0)
    np.testing.assert_array_equal(result.qrs_times, direct.qrs_times)
    np.testing.assert_array_equal(result.r_wave_times, direct.r_wave_times)


def test_reversed_lead_keeps_qs_beats():
    ecg = load_fixture_column("ecg.medicom_mtd.wavedet_reversed_excerpt", "signal_table", "ecg")
    result = wavedet(ecg[None, :], 128)
    np.testing.assert_array_equal(np.isnan(result.r_wave_times), [True, True, False])
    assert np.isfinite(result.qrs_times).all()


def test_no_detected_beats():
    result = wavedet(np.zeros(768), 256)
    assert result.r_wave_times.shape == result.qrs_times.shape == (0,)


def test_invalid_options():
    ecg = np.zeros(768)
    with pytest.raises(ValueError):
        wavedet(ecg, 256, filter_bank=waveletbank(250))
    with pytest.raises(ValueError):
        wavedet(ecg, 256, params={"qrs": {"half_windw": 0.1}})
    with pytest.raises(TypeError):
        wavedet(ecg, 256, return_wavelets="yes")
