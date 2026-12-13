"""Hand-crafted features for accelerometer windows.

Written for this project, modelled on the feature families used by the capture24
benchmark (see its feature-list.md and Chan et al. 2024): moments and quantiles of the
vector magnitude, per-axis statistics and inter-axis correlations, autocorrelation,
spectral and peak features. Vectorised over windows where possible.

Input: X of shape (n_windows, n_samples, 3) in g. Output: DataFrame (n_windows, n_features).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal, stats

SAMPLE_RATE = 100


def _lowpass(x, cutoff, fs, order=4, axis=-1):
    sos = signal.butter(order, cutoff / (0.5 * fs), btype="low", output="sos")
    return signal.sosfiltfilt(sos, x, axis=axis)


def extract_features(X: np.ndarray, fs: int = SAMPLE_RATE) -> pd.DataFrame:
    X = X.astype(np.float64)
    n_win, n, _ = X.shape
    f = {}

    # ---- vector magnitude (VM) and ENMO ------------------------------------------------
    vm = np.linalg.norm(X, axis=2)                       # (n_win, n)
    v = np.clip(vm - 1.0, -2, 2)                         # remove gravity, clip outliers (as benchmark)
    f["enmo_mean"] = np.maximum(vm - 1.0, 0).mean(axis=1)
    f["vm_mean"] = v.mean(axis=1)
    f["vm_std"] = v.std(axis=1)
    sd_ok = f["vm_std"] > 0.01
    f["vm_skew"] = np.where(sd_ok, np.nan_to_num(stats.skew(v, axis=1)), 0.0)
    f["vm_kurt"] = np.where(sd_ok, np.nan_to_num(stats.kurtosis(v, axis=1)), 0.0)
    q = np.quantile(v, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1], axis=1)
    for name, row in zip(["min", "q10", "q25", "med", "q75", "q90", "max"], q):
        f[f"vm_{name}"] = row
    f["vm_iqr"] = f["vm_q75"] - f["vm_q25"]

    # ---- per-axis statistics and orientation -------------------------------------------
    for i, ax in enumerate("xyz"):
        a = X[:, :, i]
        f[f"{ax}_mean"] = a.mean(axis=1)
        f[f"{ax}_std"] = a.std(axis=1)
        f[f"{ax}_q10"], f[f"{ax}_q90"] = np.quantile(a, [0.1, 0.9], axis=1)
    # inter-axis correlations
    Xc = X - X.mean(axis=1, keepdims=True)
    sd = np.sqrt((Xc ** 2).sum(axis=1)) + 1e-12          # (n_win, 3)
    for (i, j), name in zip([(0, 1), (0, 2), (1, 2)], ["xy", "xz", "yz"]):
        f[f"corr_{name}"] = (Xc[:, :, i] * Xc[:, :, j]).sum(axis=1) / (sd[:, i] * sd[:, j])
    # gravity-based angles from the 0.5 Hz low-passed signal (degrees)
    g = _lowpass(X, 0.5, fs, axis=1)
    gx, gy, gz = g[:, :, 0], g[:, :, 1], g[:, :, 2]
    roll = np.degrees(np.arctan2(gy, gz))
    pitch = np.degrees(np.arctan2(-gx, np.sqrt(gy ** 2 + gz ** 2)))
    f["roll_mean"], f["roll_std"] = roll.mean(axis=1), roll.std(axis=1)
    f["pitch_mean"], f["pitch_std"] = pitch.mean(axis=1), pitch.std(axis=1)

    # ---- autocorrelation of VM at 1 s lag ----------------------------------------------
    vc = v - v.mean(axis=1, keepdims=True)
    denom = (vc ** 2).sum(axis=1) + 1e-12
    lag = fs
    f["acf_1s"] = (vc[:, :-lag] * vc[:, lag:]).sum(axis=1) / denom

    # ---- spectral features of VM (Welch, 1-s segments) ----------------------------------
    freqs, P = signal.welch(v, fs=fs, nperseg=fs, noverlap=fs // 2, detrend="constant", axis=1)
    band = (freqs >= 0.3) & (freqs <= 15)
    Pb, fb = P[:, band], freqs[band]
    order = np.argsort(Pb, axis=1)[:, ::-1]
    f["dom_freq_1"] = fb[order[:, 0]]
    f["dom_power_1"] = np.take_along_axis(Pb, order[:, :1], axis=1)[:, 0]
    f["dom_freq_2"] = fb[order[:, 1]]
    f["dom_power_2"] = np.take_along_axis(Pb, order[:, 1:2], axis=1)[:, 0]
    f["total_power"] = P.sum(axis=1)
    Pn = P / (P.sum(axis=1, keepdims=True) + 1e-12)
    f["spectral_entropy"] = -(Pn * np.log(Pn + 1e-12)).sum(axis=1)
    for lo, hi in [(0, 1), (1, 3), (3, 5), (5, 10)]:
        m = (freqs >= lo) & (freqs < hi)
        f[f"power_{lo}_{hi}hz"] = P[:, m].sum(axis=1)

    # ---- peak features (5 Hz low-pass VM) -----------------------------------------------
    u = _lowpass(v, 5, fs, axis=1)
    npeaks = np.zeros(n_win)
    prom_med = np.zeros(n_win)
    for k in range(n_win):
        pk, props = signal.find_peaks(u[k], distance=int(0.2 * fs), prominence=0.25)
        npeaks[k] = len(pk) / (n / fs)
        if len(pk):
            prom_med[k] = np.median(props["prominences"])
    f["peaks_per_s"] = npeaks
    f["peak_prominence_median"] = prom_med

    return pd.DataFrame(f)
