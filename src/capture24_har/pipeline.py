"""End-to-end pipeline: per-participant QC + windowing + features, then grouped CV.

Usage (from the repo root):
    python -m capture24_har.pipeline --data-dir /path/to/capture24 --winsec 10 \
        --participants P001,P002,... --out results

Writes, under --out (summary tables, safe to commit):
    qc_participants_w{winsec}.csv   timing / signal / non-wear QC per participant
    exclusions_w{winsec}.csv        windows removed at each cleaning step, per participant
    alignment_lags_w{winsec}.csv    ENMO-vs-annotated-intensity correlation by lag
and under --cache (kept out of git):
    windows_w{winsec}.pkl           per-window features + label + participant
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from . import io_qc
from .features import extract_features


def process_participant(data_dir, pid, label_map, winsec, chunk=1500):
    t0 = time.time()
    df = io_qc.load_participant(data_dir, pid)
    qc = {"participant": pid}
    qc.update(io_qc.timing_qc(df))
    if not qc["monotonic_increasing"]:
        # sort and drop exact duplicate timestamps; counted in qc
        df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    qc.update(io_qc.signal_qc(df))
    nonwear = io_qc.detect_nonwear(df)
    qc["nonwear_h"] = float(nonwear.sum() / io_qc.SAMPLE_RATE / 3600)
    ann = df["annotation"].notna().to_numpy()
    qc["annotated_and_nonwear_h"] = float((nonwear.to_numpy() & ann).sum() / io_qc.SAMPLE_RATE / 3600)
    unmapped = df["annotation"].dropna()
    unmapped = unmapped[~unmapped.isin(label_map.index)]
    qc["n_samples_unmapped_annotation"] = int(len(unmapped))

    X, meta = io_qc.make_windows(df, label_map, winsec, nonwear=nonwear)
    del df
    feats = pd.concat(
        [extract_features(X[i:i + chunk]) for i in range(0, len(X), chunk)], ignore_index=True
    ) if len(X) else pd.DataFrame()
    ok = meta[meta["signal_ok"]].reset_index(drop=True)
    win = pd.concat([ok, feats], axis=1)
    win.insert(0, "participant", pid)

    excl = {"participant": pid, **io_qc.window_exclusion_log(meta)}
    lab_ok = win["label"].notna().to_numpy()
    lags = io_qc.alignment_check(win.loc[lab_ok, ["window_start", "label"]].reset_index(drop=True),
                                 win.loc[lab_ok, "enmo_mean"].to_numpy(), winsec)
    lags.insert(0, "participant", pid)
    qc["seconds_to_process"] = round(time.time() - t0, 1)
    return qc, excl, lags, win


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--winsec", type=int, default=10)
    p.add_argument("--participants", default="", help="comma-separated ids; default all")
    p.add_argument("--out", default="results")
    p.add_argument("--cache", default="derived",
                   help="where the per-window feature table is written (kept out of git)")
    a = p.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    dic = io_qc.load_label_dictionary(a.data_dir)
    label_map = dic[f"label:{io_qc.LABEL_SCHEME}"]
    pids = a.participants.split(",") if a.participants else io_qc.participant_files(a.data_dir)

    qcs, excls, lagss, wins = [], [], [], []
    for pid in pids:
        qc, excl, lags, win = process_participant(a.data_dir, pid, label_map, a.winsec)
        qcs.append(qc); excls.append(excl); lagss.append(lags); wins.append(win)
        print(f"{pid}: {qc['duration_h']:.1f} h, {excl['windows_kept_labelled']} labelled windows, "
              f"{qc['seconds_to_process']} s", flush=True)

    tag = f"w{a.winsec}"
    pd.DataFrame(qcs).to_csv(os.path.join(a.out, f"qc_participants_{tag}.csv"), index=False)
    pd.DataFrame(excls).to_csv(os.path.join(a.out, f"exclusions_{tag}.csv"), index=False)
    pd.concat(lagss).to_csv(os.path.join(a.out, f"alignment_lags_{tag}.csv"), index=False)
    W = pd.concat(wins, ignore_index=True)
    W.to_pickle(os.path.join(a.cache, f"windows_{tag}.pkl"))
    print(json.dumps({"participants": len(pids), "windows_signal_ok": len(W),
                      "windows_labelled": int(W['label'].notna().sum())}))


if __name__ == "__main__":
    sys.exit(main())
