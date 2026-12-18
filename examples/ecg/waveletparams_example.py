"""Customize ECG wavelet settings with attributes or partial overrides.

These values illustrate how to adjust individual settings. They are not
recommendations for a specific recording.
"""

from biosigpy.ecg import waveletparams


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


if __name__ == "__main__":
    main()
