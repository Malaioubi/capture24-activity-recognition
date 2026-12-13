"""Participant-grouped cross-validation of the window classifiers."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .io_qc import WALMSLEY_ORDER
from .models import HMMSmoother, make_rf, mode_filter

META_COLS = {"participant", "window_start", "n_samples", "full_length", "has_nan", "frac_labelled",
             "nonwear_frac", "label", "label_purity", "annotation", "signal_ok"}


def feature_columns(W: pd.DataFrame) -> list[str]:
    return [c for c in W.columns if c not in META_COLS]


def grouped_cv(W: pd.DataFrame, n_splits: int = 5, n_estimators: int = 300, seed: int = 42,
               n_jobs: int = 2) -> pd.DataFrame:
    """Out-of-fold predictions for every labelled window.

    GroupKFold on participant id: every window of a participant is in exactly one test
    fold, and no participant contributes to both training and testing of the same model.
    Windows must be sorted by participant and time (needed for the HMM / mode filter).

    Models: logistic regression (scaled), random forest, RF + 5-window mode filter,
    RF + HMM (emission from OOB probabilities on the training folds).
    """
    W = W.sort_values(["participant", "window_start"]).reset_index(drop=True)
    feats = feature_columns(W)
    X = W[feats].to_numpy(dtype=np.float64)
    y = W["label"].to_numpy(dtype=object)
    g = W["participant"].to_numpy(dtype=object)
    labels = [lab for lab in WALMSLEY_ORDER if lab in set(y)]

    out = W[["participant", "window_start", "label"]].copy()
    out["fold"] = -1
    for col in ["pred_logreg", "pred_rf", "pred_rf_mode5", "pred_rf_hmm"]:
        out[col] = None

    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, g)):
        # leakage guard: no participant may appear in both the training and the test fold
        assert not set(g[tr]) & set(g[te]), "participant leakage between train and test"
        out.loc[te, "fold"] = k
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        lr.fit(X[tr], y[tr])
        out.loc[te, "pred_logreg"] = lr.predict(X[te])

        rf = make_rf(n_estimators=n_estimators, seed=seed, n_jobs=n_jobs)
        rf.fit(X[tr], y[tr])
        assert list(rf.classes_) == sorted(labels)
        pred = rf.predict(X[te])
        out.loc[te, "pred_rf"] = pred
        out.loc[te, "pred_rf_mode5"] = mode_filter(pred, g[te], width=5)

        # reorder OOB probabilities to `labels` order for the HMM
        cls = list(rf.classes_)
        oob = rf.oob_decision_function_[:, [cls.index(lab) for lab in labels]]
        oob = np.nan_to_num(oob, nan=1.0 / len(labels))
        hmm = HMMSmoother().fit(y[tr], oob, g[tr], labels)
        out.loc[te, "pred_rf_hmm"] = hmm.predict(pred, g[te])
        print(f"fold {k}: train participants={len(set(g[tr]))}, test participants={sorted(set(g[te]))}",
              flush=True)
    return out


MODELS = {"pred_logreg": "Logistic regression", "pred_rf": "Random forest",
          "pred_rf_mode5": "RF + mode filter (5 windows)", "pred_rf_hmm": "RF + HMM"}


def summarise(out: pd.DataFrame, n_boot: int = 100, seed: int = 42):
    """Pooled metrics with participant-bootstrap 95% CIs, per-participant metrics, confusions."""
    from sklearn.metrics import confusion_matrix
    from .models import bootstrap_ci, scores

    y = out["label"].to_numpy(dtype=object)
    g = out["participant"].to_numpy(dtype=object)
    labels = [lab for lab in WALMSLEY_ORDER if lab in set(y)]
    pooled, per_part, cms = [], [], {}
    for col, name in MODELS.items():
        p = out[col].to_numpy(dtype=object)
        ci = bootstrap_ci(y, p, g, labels, n_boot=n_boot, seed=seed)
        ci.insert(0, "model", name)
        pooled.append(ci.rename_axis("metric").reset_index())
        code = {lab: i for i, lab in enumerate(labels)}
        yc = np.array([code[v] for v in y]); pc = np.array([code[v] for v in p])
        for pid in pd.unique(g):
            m = g == pid
            # macro F1 over the classes this participant actually has (avoids 0-F1 for absent classes)
            present = [code[lab] for lab in labels if lab in set(y[m])]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # balanced accuracy warns when a class is predicted but absent
                s = scores(yc[m], pc[m], present)
            s = {(f"f1_{labels[int(k[3:])]}" if k.startswith("f1_") else k): v for k, v in s.items()}
            per_part.append({"participant": pid, "model": col, "n_classes_present": len(present), **s})
        cms[col] = confusion_matrix(y, p, labels=labels)
    return pd.concat(pooled, ignore_index=True), pd.DataFrame(per_part), cms, labels
