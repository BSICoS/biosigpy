"""Compare the five ECG wavelet filters on the same Medicom beat.

Read down the columns from fine to coarse scales. The middle column shows
the actual gain without normalizing each filter.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import freqz

from biosigpy.ecg import wavedet, waveletbank


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ecg"


def main() -> None:
    # Load the ECG and use the principal QRS mark of beat 104 as the time origin.
    signals = np.genfromtxt(
        FIXTURES / "medicom_mtd_ecg_respiration.csv", delimiter=",", names=True
    )
    fs = 256

    # The filters depend only on fs. The wavelet coefficients depend on the ECG.
    bank = waveletbank(fs)
    result = wavedet(signals["ecg"], fs, filter_bank=bank, return_wavelets=True)
    block = result.wavelets.blocks[0]
    time_ms = 1000 * (signals["time"][block.first : block.last + 1] - result.qrs_times[103])
    visible = np.abs(time_ms) <= 400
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

        beat.plot(time_ms[visible], block.coefficients[visible, i], color=color)
        beat.axvline(0, linestyle="--", color="0.4")
        beat.set_xlim(-400, 400)
        for axis in axes[i]:
            axis.grid(alpha=0.3)

    axes[0, 0].set_title("Impulse response")
    axes[0, 1].set_title("Magnitude response")
    axes[0, 2].set_title("ECG wavelet coefficients")
    axes[-1, 0].set_xlabel("Lag (ms)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    axes[-1, 2].set_xlabel("Time from QRS reference (ms)")
    plt.show()


if __name__ == "__main__":
    main()
