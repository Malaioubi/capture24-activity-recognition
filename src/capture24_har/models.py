"""Models and evaluation: random forest, HMM smoothing, participant-grouped metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier


def make_rf(n_estimators: int = 300, seed: int = 42, n_jobs: int = 2) -> RandomForestClassifier:
    """Class-balanced random forest.

    The benchmark uses imblearn's BalancedRandomForestClassifier (3000 trees, per-tree
    under-sampling). Here scikit-learn's RandomForestClassifier with
    class_weight='balanced_subsample' is used to keep dependencies and compute small;
    OOB predictions are kept for fitting the HMM, as in the benchmark.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced_subsample",
        max_features="sqrt",
        min_samples_leaf=1,
        oob_score=True,
        n_jobs=n_jobs,
        random_state=seed,
    )


class HMMSmoother:
    """First-order HMM over window labels, decoded with Viterbi (log space).

    Same construction as the capture24 benchmark (hmm.py):
      * prior: uniform over classes
      * transition matrix: counted from the training labels within each participant
      * emission matrix: mean predicted class-probability given the true class, using
        out-of-bag RF probabilities on the training set (so no extra validation split).
    Observations are the RF's predicted labels.
    """

    def fit(self, y_true, proba_oob, groups, labels):
        self.labels = np.asarray(labels)
        K = len(self.labels)
        idx = {lab: i for i, lab in enumerate(self.labels)}
        yi = np.array([idx[v] for v in y_true])
        self.prior = np.ones(K) / K
        T = np.zeros((K, K))
        for g in pd.unique(groups):
            s = yi[groups == g]
            np.add.at(T, (s[:-1], s[1:]), 1)
        rows = T.sum(axis=1, keepdims=True)
        # a class never seen in training gets a uniform row (does not occur in the CAPTURE-24 runs)
        self.transition = np.where(rows > 0, T / np.where(rows > 0, rows, 1), 1.0 / K)
        self.emission = np.vstack([proba_oob[yi == k].mean(axis=0) if (yi == k).any() else np.full(K, 1.0 / K)
                                   for k in range(K)])
        return self

    def _viterbi(self, obs_idx):
        eps = 1e-16
        logT = np.log(self.transition + eps)
        logE = np.log(self.emission + eps)
        n, K = len(obs_idx), len(self.labels)
        delta = np.zeros((n, K))
        psi = np.zeros((n, K), dtype=int)
        delta[0] = np.log(self.prior + eps) + logE[:, obs_idx[0]]
        for t in range(1, n):
            scores = delta[t - 1][:, None] + logT            # (from, to)
            psi[t] = scores.argmax(axis=0)
            delta[t] = scores.max(axis=0) + logE[:, obs_idx[t]]
        path = np.zeros(n, dtype=int)
        path[-1] = delta[-1].argmax()
        for t in range(n - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def predict(self, y_pred, groups):
        """Smooth predicted labels, separately within each participant, keeping time order."""
        idx = {lab: i for i, lab in enumerate(self.labels)}
        out = np.empty(len(y_pred), dtype=object)
        for g in pd.unique(groups):
            m = groups == g
            obs = np.array([idx[v] for v in y_pred[m]])
            out[m] = self.labels[self._viterbi(obs)]
        return out


def mode_filter(y_pred, groups, width: int = 5):
    """Simple temporal smoothing baseline: centred majority vote over `width` windows."""
    out = np.empty(len(y_pred), dtype=object)
    half = width // 2
    for g in pd.unique(groups):
        m = np.flatnonzero(groups == g)
        s = y_pred[m]
        sm = s.copy()
        for i in range(len(s)):
            vals, counts = np.unique(s[max(0, i - half): i + half + 1].astype(str), return_counts=True)
            sm[i] = vals[np.argmax(counts)]
        out[m] = sm
    return out


def scores(y_true, y_pred, labels) -> dict:
    d = {
        "macro_f1": metrics.f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "cohen_kappa": metrics.cohen_kappa_score(y_true, y_pred),
        "mcc": metrics.matthews_corrcoef(y_true, y_pred),
        "balanced_accuracy": metrics.balanced_accuracy_score(y_true, y_pred),
        "accuracy": metrics.accuracy_score(y_true, y_pred),
    }
    per_class = metrics.f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    for lab, v in zip(labels, per_class):
        d[f"f1_{lab}"] = v
    return d


def bootstrap_ci(y_true, y_pred, groups, labels, n_boot: int = 100, seed: int = 42) -> pd.DataFrame:
    """Participant-level bootstrap (resample participants with replacement), as in the benchmark.

    Returns point estimate and percentile 95% CI for each metric.
    """
    rng = np.random.default_rng(seed)
    uniq = pd.unique(groups)
    by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    point = scores(y_true, y_pred, labels)
    # integer codes make the repeated metric calls much faster; results are identical
    code = {lab: i for i, lab in enumerate(labels)}
    yt = np.array([code[v] for v in y_true])
    yp = np.array([code[v] for v in y_pred])
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([by_g[g] for g in pick])
        s = scores(yt[ii], yp[ii], list(range(len(labels))))
        boots.append({(f"f1_{labels[int(k[3:])]}" if k.startswith("f1_") else k): v for k, v in s.items()})
    B = pd.DataFrame(boots)
    return pd.DataFrame({
        "estimate": pd.Series(point),
        "ci_low": B.quantile(0.025),
        "ci_high": B.quantile(0.975),
    })
