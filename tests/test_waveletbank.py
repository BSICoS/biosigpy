"""Conformance and resampling tests for ecg.waveletbank."""

import numpy as np
import pytest

from biosigpy.ecg import waveletbank
from conformance import assert_expected_outputs, case_id, cases_for_specification, load_input


@pytest.mark.parametrize(
    "case_definition",
    cases_for_specification("ecg.waveletbank"),
    ids=case_id,
)
def test_conformance(case_definition: dict[str, object]) -> None:
    bank = waveletbank(load_input(case_definition, "sampling_frequency"))
    outputs = {
        "bank_sampling_frequency": bank.sampling_frequency,
        "alignment_delays": bank.delays,
    }
    for scale, kernel in enumerate(bank.coefficients, start=1):
        outputs[f"scale_{scale}_coefficients"] = kernel
    assert_expected_outputs(outputs, case_definition)


@pytest.mark.parametrize("fs", [128, 256, 257.5, 500, 1000, 2048])
def test_resampled_filters(fs: float) -> None:
    reference = waveletbank(250)
    bank = waveletbank(fs)
    assert bank.sampling_frequency == fs
    assert len(bank.coefficients) == 5
    for i, kernel in enumerate(bank.coefficients):
        assert kernel.size == bank.lengths[i] == 2 * bank.delays[i] + 1
        np.testing.assert_array_equal(kernel, -kernel[::-1])

        # The differentiator slope in physical frequency is independent of fs.
        lags = np.arange(kernel.size) - bank.delays[i]
        original = reference.coefficients[i]
        reference_lags = np.arange(original.size) - (original.size - 1) / 2
        np.testing.assert_allclose(
            np.sum(kernel * lags) / fs,
            np.sum(original * reference_lags) / 250,
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("fs", [0, -250, np.nan, np.inf, [250]])
def test_invalid_sampling_frequency(fs) -> None:
    with pytest.raises(ValueError):
        waveletbank(fs)
