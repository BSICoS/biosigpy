"""Detect ECG beats and compare R peaks with principal QRS deflections.

The full Medicom recording is followed by a closer look at detection scales,
filter bank reuse and the distinction between R, R prime and QS complexes.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from biosigpy.ecg import wavedet, waveletbank, waveletparams


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ecg"
R_COLOR = (0.80, 0.34, 0.06)
QRS_COLOR = (0, 0.45, 0.40)


def main() -> None:
    signals = np.genfromtxt(
        FIXTURES / "medicom_mtd_ecg_respiration.csv", delimiter=",", names=True
    )
    ecg, t = signals["ecg"], signals["time"]
    fs = 256

    # For one ECG, let wavedet prepare the filters internally.
    params = waveletparams()
    result = wavedet(ecg, fs, params=params, return_wavelets=True)
    r_times, qrs_times = result.r_wave_times, result.qrs_times

    # A beat without an identifiable R still has a QRS reference for delineation.
    # When the marks coincide, the QRS dot is visible inside the R square.
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    ax.plot(t, ecg, color="0.25", label="ECG")
    r = r_times[np.isfinite(r_times)]
    ax.plot(r, ecg[np.rint(r * fs).astype(int)], "s", mfc="none", color=R_COLOR, label="R peak")
    ax.plot(qrs_times, ecg[np.rint(qrs_times * fs).astype(int)], "o", ms=3,
            color=QRS_COLOR, label="QRS reference (scale 1 zero crossing)")
    ax.set(title="R peaks and principal QRS deflections", xlim=(t[0], t[-1]),
           xlabel="Time (s)", ylabel="ECG (a.u.)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)

    # Follow the same-sign maxima from scale 4 down to scale 1. In beat 106
    # the zero crossing marks R prime, after the morphological R peak.
    block = result.wavelets.blocks[0]
    w = block.coefficients
    samples = slice(block.first, block.last + 1)
    time_ms = 1000 * (t[samples] - qrs_times[105])
    visible = (time_ms >= -180) & (time_ms <= 320)
    detection = params.detection
    thresholds = detection.thresholds * np.sqrt(np.mean(w[:, :4] ** 2, axis=0))
    refractory_ms = 1000 * detection.refractory_period
    notes = [
        f"QRS zero crossing   |   crossing_window = {1000 * detection.crossing_window:g} ms",
        f"Nearby extrema   |   adjacent_peak_window = ±{1000 * detection.adjacent_peak_window:g} ms",
        f"Competing slopes   |   redundancy_peak_ratio = {detection.redundancy_peak_ratio:g}",
        f"Link to finer scales   |   link_half_window = ±{1000 * detection.link_half_window:g} ms",
    ]
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(10, 8), layout="constrained")
    fig.suptitle("Beat 106   |   Dashed levels show the initial detection thresholds")
    axes[0].plot(time_ms[visible], ecg[samples][visible], color="0.25")
    axes[0].axvspan(0, refractory_ms, color=QRS_COLOR, alpha=0.1)
    axes[0].axvline(1000 * (r_times[105] - qrs_times[105]), ls="--", color=R_COLOR, label="R")
    axes[0].axvline(0, color=QRS_COLOR, label="R′")
    axes[0].legend(loc="upper right")
    axes[0].set(title=f"After a detection   |   refractory_period = {refractory_ms:g} ms (shaded)",
                ylabel="ECG (a.u.)", xlim=(-180, 320))
    for ax, i in zip(axes[1:], range(3, -1, -1)):
        ax.plot(time_ms[visible], w[visible, i], color=(0.16, 0.32, 0.58))
        ax.axvline(0, color=QRS_COLOR)
        for level in (-thresholds[i], thresholds[i]):
            ax.axhline(level, color=R_COLOR, ls="--")
        if i == 0:
            ax.plot(0, w[time_ms == 0, i], "o", color=QRS_COLOR)
        ax.set(title=notes[i], ylabel=f"Scale {i + 1}")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time from QRS reference (ms)")

    # Each pass could use a different recording at the same frequency.
    # Both loops filter every ECG. Include the one-time bank preparation cost.
    passes = 8
    start = perf_counter()
    for _ in range(passes):
        internal = wavedet(ecg, fs)
    internal_seconds = perf_counter() - start

    start = perf_counter()
    bank = waveletbank(fs)
    for _ in range(passes):
        reused = wavedet(ecg, fs, filter_bank=bank)
    reuse_seconds = perf_counter() - start
    np.testing.assert_array_equal(internal.r_wave_times, reused.r_wave_times)
    np.testing.assert_array_equal(internal.qrs_times, reused.qrs_times)
    print(f"{passes} passes: internal {internal_seconds:.3f} s, shared bank {reuse_seconds:.3f} s "
          f"(internal/shared {internal_seconds / reuse_seconds:.2f}x).")

    # Reverse the lead only in the third panel to illustrate a QS complex.
    reversed_result = wavedet(-ecg, fs, params=params)
    panels = [
        (ecg, result, 104, "105: reference = R"),
        (ecg, result, 105, "106: reference = R′"),
        (-ecg, reversed_result, 104, "105 reversed: QS (no R)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, (lead, beats, i, title) in zip(axes, panels):
        r, qrs = beats.r_wave_times[i], beats.qrs_times[i]
        limits = qrs + np.array([-0.24, 0.28])
        visible = (t >= limits[0]) & (t <= limits[1])
        ax.plot(t[visible], lead[visible], color="0.25", label="ECG")
        if np.isfinite(r):
            ax.plot(r, lead[round(r * fs)], "s", mfc="none", ms=10, color=R_COLOR, label="R")
        ax.plot(qrs, lead[round(qrs * fs)], "o", ms=5, color=QRS_COLOR, label="QRS reference")
        ax.set(title=title, xlim=limits, xlabel="Time (s)", ylabel="ECG (a.u.)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    plt.show()


if __name__ == "__main__":
    main()
