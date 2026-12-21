"""Delineate P, QRS and T waves on the Medicom ECG.

The first figure groups fiducials by wave across the full recording.
The second relates the search settings to the wavelet scales of beat 104.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from biosigpy.ecg import wavedel, wavedet, waveletparams


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ecg"


def main() -> None:
    data = np.genfromtxt(
        FIXTURES / "medicom_mtd_ecg_respiration.csv", delimiter=",", names=True
    )
    t, ecg, fs = data["time"], data["ecg"], 256

    # Use the principal QRS mark so a beat without an R wave can be delineated.
    # Pass the detector's wavelets to reuse the transform of this recording.
    params = waveletparams()
    beats = wavedet(ecg, fs, params=params, return_wavelets=True)
    marks = wavedel(ecg, fs, beats.qrs_times, beats.wavelets, params=params)

    # Group the marks by wave so the peaks, onsets and ends can be inspected separately.
    p_marks = [
        (marks.p_wave_onset_times, "P onset", "<"),
        (marks.p_wave_times, "P", "o"),
        (marks.p_prime_wave_times, "P′ (second peak)", "d"),
        (marks.p_wave_offset_times, "P end", ">"),
    ]
    qrs_marks = [
        (marks.qrs_onset_times, "QRS onset", "<"),
        (marks.q_wave_times, "Q", "v"),
        (marks.r_wave_times, "R", "s"),
        (marks.s_wave_times, "S", "^"),
        (marks.r_prime_wave_times, "R′", "d"),
        (marks.qrs_times, "QRS reference", "."),
        (marks.qrs_offset_times, "QRS end", ">"),
    ]
    t_marks = [
        (marks.t_wave_onset_times, "T onset", "<"),
        (marks.t_wave_times, "T", "o"),
        (marks.t_prime_wave_times, "T′ (second peak)", "d"),
        (marks.t_wave_offset_times, "T end", ">"),
    ]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 8), layout="constrained")
    for ax, title, group in zip(
        axes, ("P wave", "QRS complex", "T wave"), (p_marks, qrs_marks, t_marks)
    ):
        ax.plot(t, ecg, color="0.3", lw=0.8, label="ECG")
        for times, label, marker in group:
            times = times[np.isfinite(times)]
            if times.size:
                ax.plot(times, ecg[np.rint(times * fs).astype(int)], marker, ms=5,
                        mfc="auto" if marker == "." else "none", label=label)
        ax.set(title=title, ylabel="ECG (a.u.)", xlim=(t[0], t[-1]))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.14), ncol=8, fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (s)")

    # The shaded bands are nominal windows. The actual searches also respect
    # nearby waves, RR intervals and filter support.
    i = 103
    block = beats.wavelets.blocks[0]
    reference = marks.qrs_times[i]
    samples = slice(block.first, block.last + 1)
    time_ms = 1000 * (t[samples] - reference)
    visible = np.abs(time_ms) <= 420
    onset = 1000 * (marks.qrs_onset_times[i] - reference)
    anchor = onset if onset < 0 else -1000 * params.p.margin_before_qrs
    p_window = anchor - 1000 * np.array([params.p.window_lookback, params.p.margin_before_qrs])
    half = 1000 * params.qrs.half_window
    t_start = 1000 * params.t.min_delay_after_qrs
    p_color, qrs_color, t_color = "tab:blue", "seagreen", "tab:orange"

    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(11, 8), layout="constrained")
    fig.suptitle("Beat 104   |   Nominal search windows and delineated peaks")
    axes[0].plot(time_ms[visible], ecg[samples][visible], color="0.25")
    peaks = (marks.p_wave_times[i], marks.r_wave_times[i], marks.t_wave_times[i])
    for peak, label, color in zip(peaks, "PRT", (p_color, qrs_color, t_color)):
        if np.isfinite(peak):
            x, y = 1000 * (peak - reference), ecg[round(peak * fs)]
            axes[0].plot(x, y, "o", ms=5, color=color)
            axes[0].annotate(label, (x, y), xytext=(6, 0), textcoords="offset points")
    if np.isfinite(onset):
        axes[0].axvline(onset, ls=":", color=qrs_color, label="QRS onset")
        axes[0].legend(loc="upper left")
    axes[0].set(ylabel="ECG (a.u.)", xlim=(-420, 420))
    axes[0].margins(y=0.15)

    # Scale 2 sets QRS morphology. Scale 3 is the first choice for T crossings.
    # P requires both slopes above threshold. T requires at least one.
    a, b, c = np.rint(marks.qrs_times[i - 1 : i + 2] * fs).astype(int) - block.first
    notes = [
        f"QRS slopes   |   qrs.half_window = ±{half:g} ms",
        f"Primary T crossing   |   t.min_delay_after_qrs = {t_start:g} ms",
        f"P and T slopes   |   p.detection_fraction = {params.p.detection_fraction:g}, "
        f"t.detection_fraction = {params.t.detection_fraction:g}",
        f"Fallback   |   p.window_lookback = {1000 * params.p.window_lookback:g} ms, "
        f"p.margin_before_qrs = {1000 * params.p.margin_before_qrs:g} ms",
    ]
    for scale, ax in enumerate(axes[1:], 2):
        detail = block.coefficients[:, scale - 1]
        ax.plot(time_ms[visible], detail[visible], color="0.25")
        if scale == 2:
            ax.axvspan(-half, half, color=qrs_color, alpha=0.12)
            ax.axvline(0, color=qrs_color)
        else:
            ax.axvline(t_start, ls="--", color=t_color)
            if np.isfinite(peaks[2]):
                ax.axvline(1000 * (peaks[2] - reference), color=t_color)
        if scale >= 4:
            ax.axvspan(*p_window, color=p_color, alpha=0.10)
            if np.isfinite(peaks[0]):
                ax.axvline(1000 * (peaks[0] - reference), color=p_color)
            p_level = params.p.detection_fraction * np.sqrt(np.mean(detail[a : b + 1] ** 2))
            t_level = params.t.detection_fraction * np.sqrt(np.mean(detail[b : c + 1] ** 2))
            ax.hlines([-p_level, p_level], *p_window, ls="--", color=p_color)
            ax.hlines([-t_level, t_level], t_start, 420, ls="--", color=t_color)
        ax.set(title=notes[scale - 2], ylabel=f"Scale {scale}")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time from QRS reference (ms)")
    plt.show()


if __name__ == "__main__":
    main()
