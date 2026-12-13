"""Small checks of the pipeline code on made-up arrays (no CAPTURE-24 data needed).

Run from the repo root with:  python -m pytest tests
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from capture24_har import features, io_qc, models  # noqa: E402


def test_features_still_wrist():
    # a perfectly still wrist with gravity on z: ENMO and VM spread should be zero
    X = np.zeros((2, 1000, 3), dtype=np.float32)
    X[:, :, 2] = 1.0
    F = features.extract_features(X)
    assert F.shape[0] == 2
    assert np.allclose(F["enmo_mean"], 0) and np.allclose(F["vm_std"], 0)
    assert np.allclose(F["z_mean"], 1)


def test_dominant_frequency():
    # 2 Hz oscillation of the magnitude should give a 2 Hz dominant frequency
    t = np.arange(1000) / 100
    X = np.zeros((1, 1000, 3))
    X[0, :, 2] = 1 + 0.5 * np.sin(2 * np.pi * 2 * t)
    F = features.extract_features(X)
    assert F["dom_freq_1"].iloc[0] == 2.0


def test_hmm_removes_isolated_flip():
    labels = ["sleep", "sedentary", "light", "moderate-vigorous"]
    y_true = np.array(["sleep"] * 50 + ["sedentary"] * 50, dtype=object)
    proba = np.zeros((100, 4))
    proba[:50, 0] = 0.8; proba[:50, 1] = 0.2
    proba[50:, 1] = 0.8; proba[50:, 0] = 0.2
    hmm = models.HMMSmoother().fit(y_true, proba, np.array(["A"] * 100, dtype=object), labels)
    pred = y_true.copy()
    pred[20] = "sedentary"  # one isolated error inside a sleep bout
    out = hmm.predict(pred, np.array(["A"] * 100, dtype=object))
    assert out[20] == "sleep"


def test_window_exclusions_counted():
    n = 100 * 25  # 25 s of data at 100 Hz -> two full 10 s windows and one short one
    df = pd.DataFrame({
        "time": pd.date_range("2020-01-01", periods=n, freq="10ms"),
        "x": 0.0, "y": 0.0, "z": 1.0,
        "annotation": ["a"] * 1000 + [None] * 1500,
    }).astype({"x": "float32", "y": "float32", "z": "float32", "annotation": "string"})
    label_map = pd.Series({"a": "sleep"})
    X, meta = io_qc.make_windows(df, label_map, 10)
    log = io_qc.window_exclusion_log(meta)
    assert log["windows_total"] == 3 and log["excluded_short_window"] == 1
    assert log["excluded_unlabelled"] == 1 and log["windows_kept_labelled"] == 1
    assert X.shape == (2, 1000, 3)
