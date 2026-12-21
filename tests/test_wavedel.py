"""Shared cases and Python API checks for ecg.wavedel."""

import numpy as np
import pytest

from biosigpy.ecg import wavedel, wavedet, waveletbank, waveletparams
from conformance import (
    assert_expected_error,
    assert_expected_outputs,
    case_id,
    cases_for_specification,
    is_expected_error,
    load_fixture_column,
    load_input,
)


@pytest.mark.parametrize(
    "case_definition", cases_for_specification("ecg.wavedel"), ids=case_id
)
def test_conformance(case_definition):
    inputs = {
        item["id"]: load_input(case_definition, item["id"])
        for item in case_definition["inputs"]
    }
    options = case_definition["parameters"]
    if is_expected_error(case_definition):
        assert_expected_error(lambda: wavedel(**inputs, **options), case_definition)
        return
    result = wavedel(**inputs, **options)
    assert len(result) == 15
    assert all(column.shape == (np.size(inputs["beat_times"]),) for column in result)
    assert_expected_outputs(result._asdict(), case_definition)


def test_empty_and_all_missing():
    ecg = np.zeros(384)
    assert all(column.shape == (0,) for column in wavedel(ecg, 128, []))
    for column in wavedel(ecg, 128, [np.nan, np.nan]):
        np.testing.assert_array_equal(column, [np.nan, np.nan])
    with pytest.raises(ValueError):
        wavedel([], 128, [])


def test_sample_grid():
    ecg = np.zeros(384)
    result = wavedel(ecg, 128, 4.5 / 128, refine_qrs=False)
    np.testing.assert_array_equal(result.qrs_times, [5 / 128])
    for marks in ([-0.1 / 128], [383.1 / 128], [1, 1 + 0.1 / 128], [2, np.nan, 1], [np.inf]):
        with pytest.raises(ValueError):
            wavedel(ecg, 128, marks)


def test_reuse_at_excerpt_boundary():
    fs = 256
    ecg = np.tile(load_fixture_column("ecg.medicom_mtd.ecg_respiration", "signal_table", "ecg"), 3)
    detected = wavedet(ecg, fs, return_wavelets=True)
    qrs = detected.qrs_times
    marks = np.r_[0, qrs[(qrs > 258) & (qrs < 266)] + 2 / fs, (ecg.size - 1) / fs]
    marks[3] = np.nan
    reused = wavedel(ecg, fs, marks, detected.wavelets, filter_bank=waveletbank(fs))
    direct = wavedel(ecg[None, :], fs, marks[:, None])
    np.testing.assert_array_equal(reused, direct)
    with pytest.raises(ValueError):
        wavedel(-ecg, fs, marks, detected.wavelets)
    with pytest.raises(ValueError):
        wavedel(ecg, fs, marks, detected.wavelets, filter_bank=waveletbank(250))


def test_missing_mark_restarts_beat_history():
    ecg = load_fixture_column("ecg.medicom_mtd.wavedet_reversed_excerpt", "signal_table", "ecg")
    detected = wavedet(ecg, 128, return_wavelets=True)
    marks = detected.qrs_times.copy()
    marks[1] = np.nan
    result = wavedel(ecg, 128, marks, detected.wavelets)
    assert all(np.isnan(column[1]) for column in result)
    for i in [0, 2]:
        isolated = wavedel(ecg, 128, [marks[i]])
        np.testing.assert_array_equal(np.asarray(result)[:, i], np.asarray(isolated)[:, 0])


def test_external_marks_without_refinement():
    ecg = load_fixture_column("ecg.medicom_mtd.wavedet_reversed_excerpt", "signal_table", "ecg")
    marks = wavedet(ecg, 128).qrs_times + 1 / 128
    params = waveletparams()
    params.refinement.half_window = 0.1 / 128
    fixed = wavedel(ecg, 128, marks, refine_qrs=False)
    np.testing.assert_array_equal(fixed.qrs_times, marks)
    np.testing.assert_array_equal(wavedel(ecg, 128, marks, params=params), fixed)
    assert np.any(wavedel(ecg, 128, marks).qrs_times != marks)
