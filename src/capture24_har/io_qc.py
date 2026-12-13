"""Loading, quality control and windowing of CAPTURE-24 participant files.

Expected input (as released on the Oxford Research Archive in capture24.zip):
    <data_dir>/P001.csv.gz ... P151.csv.gz   columns: time, x, y, z, annotation
    <data_dir>/annotation-label-dictionary.csv  columns: annotation, label:<Scheme>, ...

All QC decisions are logged in a per-participant dictionary so every exclusion
can be counted and reported.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

SAMPLE_RATE = 100  # Hz, Axivity AX3 as released in CAPTURE-24
LABEL_SCHEME = "Walmsley2020"
# Ordinal intensity used for the time-alignment check (sleep < sedentary < light < MVPA)
WALMSLEY_ORDER = ["sleep", "sedentary", "light", "moderate-vigorous"]

# Non-wear rule: actipy's default (OxWearables/actipy, detect_nonwear):
# a run of >= 90 min in which the rolling standard deviation of every axis stays below 15 mg.
NONWEAR_PATIENCE_MIN = 90
NONWEAR_STD_TOL_G = 0.015


def participant_files(data_dir: str) -> list[str]:
    """Sorted list of participant ids (e.g. 'P001') present in data_dir."""
    pids = sorted(
        f.split(".")[0] for f in os.listdir(data_dir) if re.fullmatch(r"P\d{3}\.csv\.gz", f)
    )
    return pids


def load_label_dictionary(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "annotation-label-dictionary.csv")
    return pd.read_csv(path, index_col="annotation", dtype="string")


def load_participant(data_dir: str, pid: str) -> pd.DataFrame:
    """Read one participant file. Uses pyarrow's CSV engine when available (faster)."""
    path = os.path.join(data_dir, f"{pid}.csv.gz")
    dtype = {"x": "float32", "y": "float32", "z": "float32", "annotation": "string"}
    try:
        df = pd.read_csv(path, dtype=dtype, engine="pyarrow")
    except (ImportError, ValueError):
        df = pd.read_csv(path, dtype=dtype)
    df["time"] = pd.to_datetime(df["time"])
    return df


# --------------------------------------------------------------------------------------
# Quality control
# --------------------------------------------------------------------------------------
def timing_qc(df: pd.DataFrame, sample_rate: int = SAMPLE_RATE) -> dict:
    """Timestamp checks: monotonicity, regular sampling, gaps, duration."""
    t = df["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    dt = np.diff(t) / 1e6  # ms
    expected = 1000.0 / sample_rate
    tol = 0.5  # ms
    return {
        "n_samples": int(len(df)),
        "start": str(df["time"].iloc[0]),
        "end": str(df["time"].iloc[-1]),
        "duration_h": float((t[-1] - t[0]) / 3.6e12),
        "monotonic_increasing": bool(np.all(dt > 0)),
        "n_non_increasing_steps": int(np.sum(dt <= 0)),
        "n_duplicate_timestamps": int(np.sum(dt == 0)),
        "median_dt_ms": float(np.median(dt)),
        "estimated_rate_hz": float(1000.0 / np.median(dt)),
        "frac_dt_regular": float(np.mean(np.abs(dt - expected) <= tol)),
        "n_irregular_steps": int(np.sum(np.abs(dt - expected) > tol)),
        "n_gaps_gt_1s": int(np.sum(dt > 1000)),
        "max_gap_s": float(dt.max() / 1000.0),
    }


def signal_qc(df: pd.DataFrame) -> dict:
    """Missing values, clipping near the +-8 g range, label coverage."""
    xyz = df[["x", "y", "z"]].to_numpy()
    nan_rows = np.isnan(xyz).any(axis=1)
    finite = xyz[~nan_rows]
    ann = df["annotation"]
    return {
        "n_nan_rows": int(nan_rows.sum()),
        "frac_nan_rows": float(nan_rows.mean()),
        "frac_samples_abs_ge_7.9g": float(np.mean(np.abs(finite) >= 7.9)) if len(finite) else np.nan,
        "frac_annotated": float(ann.notna().mean()),
        "annotated_h": float(ann.notna().sum() / SAMPLE_RATE / 3600),
        "n_unique_annotations": int(ann.dropna().nunique()),
    }


def detect_nonwear(df: pd.DataFrame, patience_min: int = NONWEAR_PATIENCE_MIN,
                   std_tol: float = NONWEAR_STD_TOL_G) -> pd.Series:
    """Boolean per-sample non-wear mask.

    Per-minute standard deviation of each axis is computed; minutes where all three
    axes are below std_tol are 'still'. Runs of still minutes lasting at least
    patience_min are flagged as non-wear. Same rule and defaults as actipy.
    """
    s = df.set_index("time")[["x", "y", "z"]]
    std_min = s.resample("1min").std()
    still = (std_min < std_tol).all(axis=1)
    # run-length encode the still minutes
    grp = (still != still.shift()).cumsum()
    run_len = still.groupby(grp).transform("size")
    nonwear_min = still & (run_len >= patience_min)
    # map back to samples
    minute_of_sample = df["time"].dt.floor("1min")
    mask = minute_of_sample.map(nonwear_min).fillna(False).astype(bool).to_numpy()
    return pd.Series(mask, index=df.index, name="nonwear")


# --------------------------------------------------------------------------------------
# Windowing
# --------------------------------------------------------------------------------------
def make_windows(df: pd.DataFrame, label_map: pd.Series, winsec: int,
                 sample_rate: int = SAMPLE_RATE, nonwear: pd.Series | None = None):
    """Split into non-overlapping windows anchored at the first sample.

    Follows the capture24 benchmark's prepare_data.py: a window is kept only if it
    has exactly winsec*sample_rate samples and no NaNs, and its label is the most
    frequent mapped label among annotated samples. Unlike the benchmark, windows are
    also returned when unlabelled, so they can be counted (and used for the
    alignment check), and each window carries its label purity and non-wear fraction.

    Returns (X, meta) where X has shape (n_windows, winsec*sample_rate, 3) float32 and
    meta is a DataFrame with one row per window.
    """
    n = winsec * sample_rate
    t0 = df["time"].iloc[0]
    # window index from elapsed time (robust to gaps: a gap leaves windows short -> excluded)
    elapsed = (df["time"] - t0).dt.total_seconds().to_numpy()
    widx = np.floor(elapsed / winsec).astype(np.int64)

    xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    mapped = df["annotation"].map(label_map)  # NaN where unlabelled or unmapped
    nw = nonwear.to_numpy() if nonwear is not None else np.zeros(len(df), bool)

    # boundaries of each window in the (time-sorted) sample array
    change = np.flatnonzero(np.diff(widx)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(df)]])

    X, rows = [], []
    mapped_np = mapped.to_numpy(dtype=object)
    raw_np = df["annotation"].to_numpy(dtype=object)
    for s, e in zip(starts, ends):
        w = xyz[s:e]
        lab = mapped_np[s:e]
        lab_present = lab[pd.notna(lab)]
        row = {
            "window_start": df["time"].iloc[s],
            "n_samples": e - s,
            "full_length": (e - s) == n,
            "has_nan": bool(np.isnan(w).any()),
            "frac_labelled": float(len(lab_present) / max(e - s, 1)),
            "nonwear_frac": float(nw[s:e].mean()),
        }
        if len(lab_present):
            vals, counts = np.unique(lab_present.astype(str), return_counts=True)
            k = np.argmax(counts)
            row["label"] = vals[k]
            row["label_purity"] = float(counts[k] / len(lab_present))
            raw_present = raw_np[s:e][pd.notna(raw_np[s:e])].astype(str)
            rv, rc = np.unique(raw_present, return_counts=True)
            row["annotation"] = rv[np.argmax(rc)]
        else:
            row["label"] = None
            row["label_purity"] = np.nan
            row["annotation"] = None
        rows.append(row)
        if row["full_length"] and not row["has_nan"]:
            X.append(w)
        else:
            X.append(None)
    meta = pd.DataFrame(rows)
    keep_signal = meta["full_length"] & ~meta["has_nan"]
    Xarr = np.stack([x for x, k in zip(X, keep_signal) if k]) if keep_signal.any() else np.empty((0, n, 3), np.float32)
    meta["signal_ok"] = keep_signal
    return Xarr, meta


def window_exclusion_log(meta: pd.DataFrame) -> dict:
    """Count windows removed at each sequential cleaning step."""
    log = {"windows_total": int(len(meta))}
    m = meta
    log["excluded_short_window"] = int((~m["full_length"]).sum())
    m = m[m["full_length"]]
    log["excluded_nan_signal"] = int(m["has_nan"].sum())
    m = m[~m["has_nan"]]
    log["excluded_unlabelled"] = int(m["label"].isna().sum())
    m = m[m["label"].notna()]
    log["windows_kept_labelled"] = int(len(m))
    log["kept_flagged_nonwear_gt50pct"] = int((m["nonwear_frac"] > 0.5).sum())
    log["kept_label_purity_lt1"] = int((m["label_purity"] < 1).sum())
    log["kept_partially_labelled"] = int((m["frac_labelled"] < 1).sum())
    return log


# --------------------------------------------------------------------------------------
# Time-alignment (synchronisation) check between annotations and the signal
# --------------------------------------------------------------------------------------
def alignment_check(meta: pd.DataFrame, enmo: np.ndarray, winsec: int,
                    max_lag_min: int = 15) -> pd.DataFrame:
    """Spearman correlation between window ENMO and annotated intensity at a range of lags.

    meta must be restricted to signal_ok windows (same order as enmo). The annotated
    intensity is the ordinal Walmsley class (0 sleep .. 3 MVPA). If annotations and the
    accelerometer are well synchronised the correlation should peak at lag 0. A positive
    lag k means the label series is shifted k windows later relative to the signal.
    """
    from scipy.stats import spearmanr

    order = {lab: i for i, lab in enumerate(WALMSLEY_ORDER)}
    # regular grid of windows so a lag is a fixed time shift
    t = pd.to_datetime(meta["window_start"])
    grid_idx = ((t - t.iloc[0]).dt.total_seconds() // winsec).astype(int).to_numpy()
    L = grid_idx.max() + 1
    e = np.full(L, np.nan)
    y = np.full(L, np.nan)
    e[grid_idx] = enmo
    y[grid_idx] = meta["label"].map(order).to_numpy(dtype=float)
    max_lag = int(max_lag_min * 60 // winsec)
    out = []
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            a, b = e[: L - k], y[k:]
        else:
            a, b = e[-k:], y[: L + k]
        ok = ~np.isnan(a) & ~np.isnan(b)
        rho = spearmanr(a[ok], b[ok]).statistic if ok.sum() > 50 else np.nan
        out.append({"lag_windows": k, "lag_s": k * winsec, "spearman_rho": rho, "n": int(ok.sum())})
    return pd.DataFrame(out)
