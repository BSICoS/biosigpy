"""Private ECG wavelet preparation and fiducial searches."""

import numpy as np
import pytest

from biosigpy.ecg import waveletbank
from biosigpy.ecg._wavelet_search import (
    adjacent_extremum,
    modulus_maxima,
    wave_boundary,
    zero_crossing,
)
from biosigpy.ecg._wavelets import prepare_wavelets, search_coefficients, wavelet_block


@pytest.mark.parametrize("fs", [250, 256, 257.5])
def test_aligned_coefficients_and_support(fs: float) -> None:
    ecg = np.zeros(1024)
    ecg[512] = 1
    wavelets, _ = prepare_wavelets(ecg, fs, True)
    block = wavelets.blocks[0]
    bank = wavelets.filters
    support, masked = search_coefficients(bank, block, block.coefficients)

    for scale, kernel in enumerate(bank.coefficients):
        start = 512 - bank.delays[scale] - block.first
        np.testing.assert_array_equal(masked[start : start + kernel.size, scale], kernel)
        first, last = support[:, scale]
        assert first == (0 if fs == 250 else bank.delays[scale])
        assert last == block.last - block.first - first
        assert np.isfinite(masked[first : last + 1, scale]).all()
        assert np.isnan(masked[:first, scale]).all()
        assert np.isnan(masked[last + 1 :, scale]).all()
    assert np.all(block.coefficients[np.isnan(masked)] == 0)


@pytest.mark.parametrize("fs, overlap", [(250, 500), (256, 511), (257.25, 513)])
def test_streamed_and_retained_excerpts(fs: float, overlap: int) -> None:
    ecg = np.arange(round(550 * fs), dtype=float)
    retained, _ = prepare_wavelets(ecg, fs, True)
    streamed, _ = prepare_wavelets(ecg, fs, False, filter_bank=retained.filters)
    assert len(retained.blocks) == len(streamed.blocks) == 3
    assert retained.blocks[-1].stop == ecg.size - 1
    for i, block in enumerate(streamed.blocks):
        assert block.coefficients is None
        if i:
            assert streamed.blocks[i - 1].last - block.first + 1 == overlap
        np.testing.assert_array_equal(
            wavelet_block(ecg, streamed.filters, block), retained.blocks[i].coefficients
        )


def test_reuse_requires_the_same_ecg_and_rate() -> None:
    ecg = np.zeros(1024)
    bank = waveletbank(256)
    retained, context = prepare_wavelets(ecg, 256, True, filter_bank=bank)
    reused, fresh = prepare_wavelets(ecg.copy(), 256, True, retained)
    assert reused is retained and fresh is not context
    bank.coefficients[0][:] = 0
    assert retained.filters.coefficients[0].any()
    with pytest.raises(ValueError):
        prepare_wavelets(ecg, 250, True, filter_bank=bank)
    ecg[0] = 1
    with pytest.raises(ValueError):
        prepare_wavelets(ecg, 256, True, retained)


@pytest.mark.parametrize("signal", [[], [np.nan] * 500, [0] * 91])
def test_invalid_ecg(signal) -> None:
    with pytest.raises(ValueError):
        prepare_wavelets(signal, 250, False)


def test_plateau_center_in_search_order() -> None:
    signal = np.array([np.nan, 0, 3, 3, 0, -2, -2, 0, np.nan])
    np.testing.assert_array_equal(modulus_maxima(signal, 1, 2, 0), [2, 5])
    np.testing.assert_array_equal(modulus_maxima(signal, 3, 2, -1), [5])
    assert adjacent_extremum("after", signal, 10) == 12
    assert adjacent_extremum("before", signal, 18) == 16


def test_crossing_uses_first_pair_and_closest_sample() -> None:
    assert zero_crossing(np.array([-2, 2, 0])) == 0
    assert zero_crossing(np.array([-2, 1, 0])) == 1
    assert zero_crossing(np.array([2, 0, 0])) == 1
    assert zero_crossing(np.array([1, np.nan, -1])) is None


def test_boundary_minimum_threshold_and_padding() -> None:
    support = np.array([2, 10])
    assert wave_boundary("offset", 4, np.array([8, 6, 4, 5]), 2, support) == (6, 6)
    assert wave_boundary("onset", 6, np.array([1, 3, 8]), 2, support) == (5, 5)
    assert wave_boundary("offset", 8, np.array([8, 7, 6]), 2, support) == (10, 10)
    boundary, limit = wave_boundary("offset", 9, np.array([8, 7, 0]), 2, support)
    assert np.isnan(boundary) and limit == 10
    assert np.isnan(wave_boundary("onset", 1, np.array([1, 8]), 2, support)).all()
