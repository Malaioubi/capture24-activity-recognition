"""Figures. Plain matplotlib; styling (font sizes, spines) is left to rcParams."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .io_qc import WALMSLEY_ORDER

# Colour-blind-safe (Okabe-Ito) colours, one per intensity class, used in every figure
CLASS_COLORS = {"sleep": "#0072B2", "sedentary": "#E69F00", "light": "#009E73",
                "moderate-vigorous": "#CC79A7"}
CLASS_NAMES = {"sleep": "Sleep", "sedentary": "Sedentary", "light": "Light",
               "moderate-vigorous": "MVPA"}


def set_style():
    """Small, consistent figure style (sizes in points for a 7.2-inch-wide figure)."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
    })


def plot_day(df: pd.DataFrame, win: pd.DataFrame, winsec: int, figsize=(7.2, 3.2)):
    """One participant's recording: 1-min mean ENMO with the annotated class as a band."""
    s = df.set_index("time")[["x", "y", "z"]]
    enmo = (np.sqrt((s ** 2).sum(axis=1)) - 1).clip(lower=0) * 1000  # mg
    enmo_min = enmo.resample("1min").mean()
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                   gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08})
    ax0.plot(enmo_min.index, enmo_min.values, lw=0.6, color="#333333")
    ax0.set_ylabel("Acceleration, ENMO\n(mg, 1-min mean)")
    ax0.set_yscale("symlog", linthresh=10)
    ax0.set_ylim(bottom=0)
    ax0.set_title("Wrist acceleration and camera/diary labels over one recording")
    t = pd.to_datetime(win["window_start"])
    for lab in WALMSLEY_ORDER:
        m = (win["label"] == lab).to_numpy()
        ax1.bar(t[m], 1, width=pd.Timedelta(seconds=winsec), align="edge",
                color=CLASS_COLORS[lab], linewidth=0)
    ax1.set_yticks([])
    ax1.set_ylabel("Label", rotation=0, ha="right", va="center")
    for sp in ("left", "top", "right"):
        ax1.spines[sp].set_visible(False)
    handles = [Patch(color=CLASS_COLORS[k], label=CLASS_NAMES[k]) for k in WALMSLEY_ORDER]
    handles.append(Patch(facecolor="white", edgecolor="#999999", label="Unlabelled"))
    ax1.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.9),
               frameon=False, handlelength=1.0, columnspacing=1.0)
    import matplotlib.dates as mdates
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.set_xlabel("Clock time")
    return fig


def plot_label_distribution(W: pd.DataFrame, winsec: int, figsize=(7.2, 2.8)):
    """Left: total labelled hours per class. Right: per-participant share of each class."""
    hours = W.groupby("label").size().reindex(WALMSLEY_ORDER) * winsec / 3600
    share = (W.groupby(["participant", "label"]).size().unstack().reindex(columns=WALMSLEY_ORDER)
             .fillna(0))
    share = share.div(share.sum(axis=1), axis=0) * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1, 1.4]})
    names = [CLASS_NAMES[k] for k in WALMSLEY_ORDER]
    a.bar(names, hours.values, color=[CLASS_COLORS[k] for k in WALMSLEY_ORDER])
    for i, v in enumerate(hours.values):
        a.text(i, v, f"{v:.0f}", ha="center", va="bottom")
    a.set_ylabel("Labelled time (h)")
    a.set_title("Sleep and sedentary time dominate")
    rng = np.random.default_rng(0)
    for i, k in enumerate(WALMSLEY_ORDER):
        x = i + rng.uniform(-0.12, 0.12, len(share))
        b.scatter(x, share[k], s=12, color=CLASS_COLORS[k], alpha=0.8, linewidth=0)
        b.plot([i - 0.25, i + 0.25], [share[k].median()] * 2, color="black", lw=1.5)
    b.set_xticks(range(4), names)
    b.set_ylabel("Share of participant's\nlabelled time (%)")
    b.set_title(f"Per participant (n = {len(share)}); line = median")
    b.margins(x=0.04, y=0.06)
    fig.tight_layout()
    return fig


def plot_confusion(cm_counts: np.ndarray, labels, title: str, figsize=(3.5, 3.1)):
    """Row-normalised confusion matrix (% of each true class), with counts' row totals."""
    cm = cm_counts / cm_counts.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    names = [CLASS_NAMES[k] for k in labels]
    ax.set_xticks(range(len(labels)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), [f"{n}\n(n={int(t/1000)}k)" if t >= 1000 else f"{n}\n(n={int(t)})"
                                       for n, t in zip(names, cm_counts.sum(axis=1))])
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                    color="white" if cm[i, j] > 55 else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class (windows)")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("% of true class")
    for sp in ax.spines.values():
        sp.set_visible(False)
    return fig


def plot_smoothing_effect(per_part: pd.DataFrame, figsize=(7.2, 2.8)):
    """Per-participant macro F1 and kappa for each model, paired lines between models."""
    models = ["pred_logreg", "pred_rf", "pred_rf_mode5", "pred_rf_hmm"]
    names = ["Logistic\nregression", "Random\nforest", "RF + mode\nfilter (5)", "RF + HMM"]
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=False)
    for ax, metric, lab in zip(axes, ["macro_f1", "cohen_kappa"], ["Macro F1", "Cohen's kappa"]):
        P = per_part.pivot(index="participant", columns="model", values=metric)[models]
        for _, row in P.iterrows():
            ax.plot(range(4), row.values, color="#BBBBBB", lw=0.7, zorder=1)
        ax.scatter(np.tile(range(4), len(P)), P.values.ravel(), s=10, color="#777777", zorder=2)
        med = P.median()
        ax.plot(range(4), med.values, color="#D55E00", lw=2, marker="D", ms=5, zorder=3,
                label="Median over participants")
        ax.set_xticks(range(4), names)
        ax.set_ylabel(f"{lab} (per participant)")
        ax.margins(x=0.06, y=0.06)
    axes[0].set_title("Per-participant scores by model")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=1, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    return fig
