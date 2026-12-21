"""Customize ECG wavelet settings with attributes or partial overrides.

These values illustrate how to adjust individual settings. They are not
recommendations for a specific recording.
"""

from pathlib import Path

import numpy as np

from biosigpy.ecg import wavedel, wavedet, waveletparams


def main() -> None:
    # Start with the defaults and edit the settings of interest.
    params = waveletparams()
    params.detection.refractory_period = 0.2
    params.qrs.half_window = 0.12
    params.p.detection_fraction = 0.04
    params.t.detection_fraction = 0.3

    # Alternatively, supply just the changes. Time settings are in seconds.
    overrides = {
        "detection": {"refractory_period": 0.2},
        "qrs": {"half_window": 0.12},
        "p": {"detection_fraction": 0.04},
        "t": {"detection_fraction": 0.3},
    }

    # Both forms resolve to the same validated settings.
    assert waveletparams(params) == waveletparams(overrides)

    # Use the same settings for detection and delineation of the Medicom ECG.
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "ecg"
    signals = np.genfromtxt(
        fixtures / "medicom_mtd_ecg_respiration.csv", delimiter=",", names=True
    )
    ecg, fs = signals["ecg"], 256
    beats = wavedet(ecg, fs, params=params, return_wavelets=True)
    fiducials = wavedel(ecg, fs, beats.qrs_times, beats.wavelets, params=params)
    assert fiducials.qrs_times.shape == beats.qrs_times.shape


if __name__ == "__main__":
    main()
