# Changelog

This file is the authoritative release history. GitHub Releases reuse the corresponding version section.

## Unreleased

## 2.1.0 - 2026-12-21

- Added `wavedet` for ECG beat detection and `wavedel` for delineating P, QRS and T waves at supplied beat times. Use `return_wavelets=True` in `wavedet` to reuse the wavelets in `wavedel`.
- Added `waveletbank` to reuse filters across ECGs sampled at the same frequency via `filter_bank`, and `waveletparams` to inspect defaults or override individual settings via `params` in both functions.

## 2.0.0 - 2026-12-01

- Added Python 3.14 and 3.15 support. The supported range is Python 3.10 through 3.15.
- The stable release includes PPG pulse detection (`pulsedet`), delineation (`pulsedel`), envelope estimation (`pulsenv`) and respiratory cycle amplitude estimation (`tidalvolume`).
- When upgrading from 0.3.x, update imports of `nan_filter`, `nan_filtfilt`, `lpd_filter` and `snap_to_peak` to `nanfilter`, `nanfiltfilt`, `lpdfilter` and `snaptopeak`. Pass zero-based sample positions to `snaptopeak` and interpret its output on that same grid.

## 2.0.0-beta - 2026-11-20

- Added `resp.tidalvolume` for cycle amplitude and respiratory envelopes with optional gap-limited interpolation.

- Added `ppg.pulsenv` with precomputed fiducials and gap-limited PCHIP. Added the `points` selector to `ppg.pulsedel`.

- Breaking: renamed `ppg.pulsedetection` to `ppg.pulsedet`.

- Added `ppg.pulsedel`, returning apex, basal, mid-amplitude and onset times. Omitting the derivative silently returns NaN onset times for every detection.

## 1.1.0-beta - 2026-11-18

- Added `ppg.pulsedetection` with continuous adaptive state, refined times in seconds, optional inactivity resets, and an example of recovery after a gain change.

- Fixed `hjorth_artifacts(plotflag=True)` to display its figure. Plotting examples now display figures directly and no longer offer `--save-figure`. Fixed the squared-derivative plot in the Pan–Tompkins example.

## 1.0.0-beta - 2026-11-13

- Prepared the first 1.x beta with exact Biosiglib conformance, full release-time tests, and normalized Python package versions.

- Added peakedness and ispeaky with band concentration, relative peak height and inclusive threshold classification.

- Added nanpwelch with rectangular or explicit windows, NaN-aware segmentation, channel alignment and modulo folding for short FFTs.

- Added ppg.hjorth_artifacts with shared Hjorth window decisions and time-based artifact merging.

- Breaking: snaptopeak now accepts and returns zero-based sample positions. Updated pantompkins to use native indices throughout without changing R-wave times.

- Added hjorth with mean-square power, mobility, frequency spread, and shared conformance coverage.

- Added localmax with vector and matrix axis support and zero-based sample positions.

- Added slicesignal with windows as rows, optional tail padding, and nominal time centers.

- Added findsequences with zero-based inclusive run boundaries, exact equality, category ordering, and shared conformance coverage.

- Added interpgap with linear, nearest, PCHIP, and not-a-knot spline interpolation and shared conformance coverage.

- Breaking: renamed the public nan_filter, nan_filtfilt, lpd_filter, and snap_to_peak functions and modules to nanfilter, nanfiltfilt, lpdfilter, and snaptopeak. Updated imports, examples, tests, and API documentation; numerical behavior is unchanged.

- Added expandnans with symmetric original-mask expansion, explicit half-way rounding, and shared analytical cases.

- Added tools.trimnans, shared conformance tests, and Python API documentation.

## 0.3.4 - 2026-08-26

- Added CFF 1.2.0 metadata for citing the exact Biosigpy release and its confirmed software authors.
- Documented version-specific software citation alongside the original publications cataloged by Biosiglib.
- Added release validation for CFF structure, version, date, tag, and inclusion in the source distribution.

## 0.3.3 - 2026-08-18

- Optimized `tools.snap_to_peak` by indexing NaN gaps once and reusing finite-segment boundaries, eliminating repeated full-signal scans while preserving refined detections.
- Added a fast path for finite ECG signals and logarithmic gap lookup for signals containing NaN segments.
- Updated GitHub workflows to `actions/checkout@v7` and `actions/setup-python@v7`, removing the deprecated Node.js 20 action runtime.

## 0.3.2 - 2026-08-18

- Optimized `hrv.osp` by applying the orthogonal projection associatively, avoiding the square projection matrix while preserving the defined decomposition.
- Reduced the projection step from quadratic to linear memory in the signal length, improving repeated five-minute HRV window processing when the signal is much longer than the respiratory subspace order.

## 0.3.1 - 2026-08-13

- Added trusted publishing to release the verified wheel and source distribution to PyPI without long-lived credentials.
- Reused the exact tested distributions for both the GitHub and PyPI releases, with PyPI provenance attestations generated by the publishing action.
- Documented direct installation from PyPI with `python -m pip install biosigpy` while retaining GitHub release artifacts as a fallback.

## 0.3.0 - 2026-08-12

- Simplified the public documentation to Home, Installation, and API; moved contributor guidance to `CONTRIBUTING.md` and linked examples directly from function pages.
- Replaced hardcoded package versions in installation documentation with the latest GitHub release.
- Replaced `conformance.json` with a one-line `biosiglib.lock` against one exact Biosiglib commit; removed per-specification statuses, entry points, and duplicated release and repository metadata.
- Discover every specification and shared case in the pinned Biosiglib commit, rejecting specifications without cases and uncollected cases without a support filter.
- Changed the Biosiglib pin workflow to validate a commit before release rather than propagating partial support after release.
- Implemented the shared `ecg.baselineremove` contract with structured warning metadata, explicit finite-real validation, canonical fiducial normalization, local averaging, and MATLAB-compatible spline interpolation and extrapolation.
- Added all eight shared conformance cases, public re-exports, API documentation, and a direct Python port of the Biosigmat baseline-removal example.
- Implemented the sampled Biosiglib `hrv.ipfm` contract with the canonical edge-stabilized B-spline, uniform output grid, and optional TVIPFM signal.
- Consumed all six shared `hrv.ipfm` cases directly from Biosiglib, including the Biosigmat-backed nonuniform-event and TVIPFM fixture.
- Added an executable IPFM example aligned with the Biosigmat workflow and using the same first 100 Medicom MTD event times.
- Pinned conformance to the Biosiglib v2.0.0 release target at commit `9f2370451c6b77296c2714f719132edb7fa034c0`.

## 0.2.0 - 2026-08-04

[GitHub release](https://github.com/BSICoS/biosigpy/releases/tag/v0.2.0)

- Implemented the Biosiglib `hrv.removefp` contract with strict input order, fixed adaptive-baseline settings, and simultaneous one-pass removal.
- Implemented the Biosiglib `hrv.fillgaps` contract with a named two-field result, configurable empirical thresholds, segment-wide iterative PCHIP reconstruction, exact duration preservation, over-insertion fallback, and NaN-marked unresolved gaps.
- Added optional interactive `fillgaps` debugging that displays every reconstruction attempt and waits for explicit user inspection without changing normative results or affecting normal calls.
- Aligned the Python `removefp` and `fillgaps` examples with the identical Medicom MTD timing fixture and transformations used by Biosigmat.
- Added automatic shared-case coverage, Python-native API tests, public re-exports, API documentation, and dedicated executable examples for `removefp` and `fillgaps`.
- Pinned conformance to Biosiglib v1.2.1 at commit `050a0527741415d4099ed6e2d8ba873fc76cf577`.

## 0.1.0 - 2026-08-03

[GitHub release](https://github.com/BSICoS/biosigpy/releases/tag/v0.1.0)

- Published the first reproducible pre-1.0 Biosigpy release as a wheel and source distribution with SHA-256 checksums.
- Added one authoritative implementation-version source, installed package metadata, and `biosigpy.__version__`.
- Documented and tested Python 3.10–3.13, NumPy 1.26.4+, and SciPy 1.11.4+.
- Added the initial documentation scaffold.
- Documented the current Biosiglib v1.0.0 conformant algorithm set.
- Aligned `hrv.tdmetrics` with the Biosiglib minimum-data contract, returning `NaN` only for metrics that are undefined for the available valid intervals.
- Discovered and executed every shared case for each conformant specification, with a collection gate that detects unexecuted cases added by Biosiglib.
- Implemented the complete `ecg.sloperange` contract with a named, unpackable five-field result, signal-aligned slope vectors, zero-based extrema positions, boundary `NaN` values, earliest-sample tie handling, shared conformance cases, public API documentation, and an executable visual-inspection example.
- Reached conformance for all eight specifications published by Biosiglib v1.0.0.
- Pinned that contract to Biosiglib v1.0.0 at commit `ea2d5ded43e1348342f0db4fbd97d754b90a28c9`.
