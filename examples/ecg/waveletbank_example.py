"""Compare the five ECG wavelet filters on the same Medicom beat.

Read down the columns from fine to coarse scales. The middle column shows
the actual gain without normalizing each filter.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import freqz, lfilter

from biosigpy.ecg import waveletbank


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ecg"


def main() -> None:
    # Load the ECG and use the annotated R wave of beat 104 as the time origin.
    signals = np.genfromtxt(
        FIXTURES / "medicom_mtd_ecg_respiration.csv", delimiter=",", names=True
    )
    marks = np.genfromtxt(
        FIXTURES / "medicom_mtd_r_wave_timing.csv", delimiter=",", names=True
    )
    fs = 256
    time_ms = 1000 * (signals["time"] - marks["r_wave_times"][103])
    visible = np.flatnonzero(np.abs(time_ms) <= 400)

    # The filters depend only on fs. The wavelet coefficients depend on the ECG.
    bank = waveletbank(fs)
    limit_ms = 1000 * max(bank.delays) / fs
    fig, axes = plt.subplots(5, 3, figsize=(11, 8), sharex="col", layout="constrained")
    fig.suptitle("Wavelet bank at 256 Hz   |   Medicom beat 104")
    for i, kernel in enumerate(bank.coefficients):
        impulse, magnitude, beat = axes[i]
        color = f"C{i}"

        # Center the impulse response using the alignment delay for this scale.
        lag_ms = 1000 * (np.arange(kernel.size) - bank.delays[i]) / fs
        impulse.plot(lag_ms, kernel, ".-", color=color)
        impulse.set(xlim=(-limit_ms, limit_ms), ylabel=f"Scale {i + 1}")

        frequency, response = freqz(kernel, worN=2048, fs=fs)
        magnitude.plot(frequency, np.abs(response), color=color)
        magnitude.set_xlim(0, fs / 2)

        # Align the causal output with the original ECG sample grid.
        filtered = lfilter(kernel, 1, signals["ecg"])
        beat.plot(time_ms[visible], filtered[visible + bank.delays[i]], color=color)
        beat.axvline(0, linestyle="--", color="0.4")
        beat.set_xlim(-400, 400)
        for axis in axes[i]:
            axis.grid(alpha=0.3)

    axes[0, 0].set_title("Impulse response")
    axes[0, 1].set_title("Magnitude response")
    axes[0, 2].set_title("ECG wavelet coefficients")
    axes[-1, 0].set_xlabel("Lag (ms)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    axes[-1, 2].set_xlabel("Time from R wave (ms)")
    plt.show()


if __name__ == "__main__":
    main()
