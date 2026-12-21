"""QRS morphology from supplied wavelet marks, before P and T delineation."""

import numpy as np
import pytest

from biosigpy.ecg import waveletparams
from biosigpy.ecg._delineate_qrs import delineate_qrs
from biosigpy.ecg._wavelets import prepare_wavelets, search_coefficients
from conformance import load_fixture_column


QRS_COLUMNS = {
    "qrs_onset": "qrs_onset_times",
    "q": "q_wave_times",
    "r": "r_wave_times",
    "s": "s_wave_times",
    "r_prime": "r_prime_wave_times",
    "qrs_offset": "qrs_offset_times",
}


@pytest.mark.parametrize(
    "signal_id, marks_id, fs",
    [
        ("ecg_respiration", "wavedet_fiducials", 256),
        ("wavedet_reversed_excerpt", "wavedet_reversed_excerpt", 128),
    ],
)
def test_medicom_morphology(signal_id, marks_id, fs):
    ecg = load_fixture_column(f"ecg.medicom_mtd.{signal_id}", "signal_table", "ecg")
    fixture = f"ecg.medicom_mtd.{marks_id}"
    marks = load_fixture_column(fixture, "fiducial_table", "qrs_times") * fs
    wavelets, _ = prepare_wavelets(ecg, fs, True)
    block = wavelets.blocks[0]
    support, w = search_coefficients(wavelets.filters, block, block.coefficients)

    position = {name: np.full(marks.size, np.nan) for name in QRS_COLUMNS}
    position["qrs"] = marks
    delineate_qrs(position, range(marks.size), block.first, w, support, fs, waveletparams().qrs)

    for name, column in QRS_COLUMNS.items():
        expected = load_fixture_column(fixture, "fiducial_table", column) * fs
        if name == "qrs_offset":
            # The later T-wave checks can discard an otherwise valid offset.
            keep = np.isfinite(expected)
            np.testing.assert_array_equal(position[name][keep], expected[keep])
        else:
            np.testing.assert_array_equal(position[name], expected)


@pytest.mark.parametrize(
    "annotation_type, expected_limit", [("qrs_offset", 99), ("t_offset", 124)]
)
def test_excerpt_overlap(annotation_type, expected_limit):
    ecg = load_fixture_column("ecg.medicom_mtd.ecg_respiration", "signal_table", "ecg")
    wavelets, _ = prepare_wavelets(ecg[:512], 256, True)
    block = wavelets.blocks[0]
    support, w = search_coefficients(wavelets.filters, block, block.coefficients)

    # The first Medicom beat starts before the supplied previous offset.
    position = {name: np.full(2, np.nan) for name in QRS_COLUMNS}
    position["qrs"] = np.array([99, 151])
    position["qrs_offset"][0] = 144
    position["t"] = np.array([119, np.nan])
    position["t_prime"] = np.array([124, np.nan])
    position["t_offset"] = np.array([144, np.nan])
    last_beat, limit = delineate_qrs(
        position, range(1, 2), 0, w, support, 256, waveletparams().qrs, 144, annotation_type
    )
    assert last_beat == 1
    assert limit == expected_limit
    assert position["qrs_onset"][1] == 138
    assert np.isnan(position["t_offset"][0]) == (annotation_type == "t_offset")
