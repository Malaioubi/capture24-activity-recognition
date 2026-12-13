# Activity-intensity recognition on CAPTURE-24 wrist accelerometer data

A small project in which I clean, quality-check and model a subset of the CAPTURE-24 dataset: free-living,
wrist-worn accelerometer recordings labelled from wearable-camera images and sleep diaries. I wanted to work
through the full path from raw sensor files to a validated classifier: checking the timestamps and the signal,
checking that the labels line up in time with the accelerometer, cutting the data into windows, extracting
features, and evaluating a model on people it has not seen. Everything is run from one notebook,
[`notebooks/capture24_analysis.ipynb`](notebooks/capture24_analysis.ipynb), and every number below comes from
its last clean run (the tables it writes are in [`results/`](results)).

## Data

**CAPTURE-24** (Chan et al., 2024) contains about 24 hours of Axivity AX3 wrist accelerometer data (tri-axial,
100 Hz, ±8 g) from each of 151 adults in Oxfordshire, with 3,883 hours recorded and 2,562 hours annotated. The
annotations come from wearable cameras (an image every 20 to 40 seconds) and sleep diaries, coded with the
Compendium of Physical Activities.

* Source: Oxford University Research Archive, <https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001>,
  file `capture24.zip` (6.4 GB, 6,902,652,480 bytes, downloaded 13 December 2026), DOI 10.5287/bodleian:NGx0JOMP5.
* Licence: CC BY 4.0. The record also asks users to keep the data confidential and not to try to identify
  anyone in it. For that reason **this repository contains no data**: only code, figures and summary tables.
  Per-window feature tables and predictions stay on my machine (`derived/` and `data/` are git-ignored).
* According to the dataset's datasheet, the released files were already calibrated and resampled, and the
  timestamps were shifted for anonymisation, so clock times are not real times of day.

I used 20 of the 151 participants, chosen at random with a fixed seed (`numpy.random.default_rng(42)`):
P012, P014, P020, P029, P059, P060, P069, P075, P076, P088, P097, P103, P105, P106, P111, P116, P118, P126,
P138, P140.

### How to get the data and run the notebook

1. Download `capture24.zip` from the ORA page above and unzip it (or extract only the 20 participant files plus
   `annotation-label-dictionary.csv`).
2. `pip install -r requirements.txt`
3. Point the notebook at the folder with the `P*.csv.gz` files, for example
   `export CAPTURE24_DIR=/path/to/capture24`, then run `notebooks/capture24_analysis.ipynb` from top to bottom.
   On a 2-core machine it took 20 to 28 minutes in my runs.

The small tests in `tests/` use made-up arrays and do not need the data (`python -m pytest tests`).

## Method

I followed the conventions of the group's benchmark code ([OxWearables/capture24](https://github.com/OxWearables/capture24))
where I could, and say below where I did not.

1. **Labels.** The four-class `Walmsley2020` scheme (sleep, sedentary, light, moderate-to-vigorous physical
   activity (MVPA)), taken directly from the `label:Walmsley2020` column of `annotation-label-dictionary.csv`.
   All 206 annotations in the dictionary map to a class, and every annotation in my subset is in the dictionary.
   The scheme is not a pure MET threshold (sitting at a computer at 1.5 MET is sedentary, for example), so I used
   the dictionary rather than recreating it.
2. **Quality control** per participant: monotonic timestamps, duplicate timestamps, sampling interval, gaps,
   missing values, values near the ±8 g limit, share of time annotated, and a non-wear check with the same rule
   and defaults as the group's `actipy` package (at least 90 minutes with every axis below 15 mg standard
   deviation).
3. **Time alignment** between labels and signal: for each participant I correlate the window ENMO with the
   annotated intensity (0 to 3) while shifting the labels by up to ±15 minutes. If the labels are in sync, the
   correlation should peak at zero lag. I tested the check by shifting one participant's labels by known amounts
   (0, +300 and -600 s); it recovered each shift exactly.
4. **Windowing.** Non-overlapping 10-second windows (the benchmark's setting), repeated with 30-second windows. A
   window is kept only if it is full length with no missing samples and has at least one annotated sample; its
   label is the most frequent label among its annotated samples, as in the benchmark's `prepare_data.py`. Every
   excluded window is counted.
5. **Features.** 45 hand-crafted features per window: moments and quantiles of the vector magnitude, ENMO,
   per-axis means, spreads and correlations, gravity angles, autocorrelation at 1 s, dominant frequencies, band
   powers, spectral entropy and peak counts. These are my own implementation of the same families of features
   as the benchmark, not a copy of its code. I checked four windows by hand against the raw file (values and
   labels matched exactly).
6. **Models.** Logistic regression (standardised features) as a simple reference; a random forest (300 trees,
   class-balanced weights); the forest followed by a 5-window majority (mode) filter; and the forest followed by
   a hidden Markov model built the same way as the benchmark's `hmm.py` (transitions counted from training
   labels, emissions from out-of-bag forest predictions, Viterbi decoding per participant).
7. **Evaluation.** 5-fold `GroupKFold` with the participant as the group, so the models are always tested on
   people they were not trained on (16 participants for training and 4 for testing in each fold). The code
   asserts that no participant is in both sets. Metrics are pooled over all out-of-fold windows, with 95%
   intervals from resampling participants with replacement 100 times, as in the benchmark.

## Results

### Quality control

| Check (20 participants) | Result |
|---|---|
| Recorded time (from sample counts) | 517.5 h |
| Annotated time | 322.5 h |
| Timestamps monotonic, no duplicates | yes, all 20 |
| Sampling rate | 100 Hz; every step is exactly 10 ms apart from 2 gaps |
| Gaps over 1 s | 2 (P060: 2.3 h, P097: 3.9 h; 6.2 h in total) |
| Missing samples | 0 |
| Non-wear (actipy rule) | none detected; the longest still period in any participant was 72 min |
| Annotations not in the label dictionary | 0 |

The dataset had clearly been cleaned before release, so the QC mostly confirmed that. The two gaps are handled by
the windowing: windows that cross a gap are short and are dropped.

**Window exclusions**

| | 10-s windows | 30-s windows |
|---|---:|---:|
| Windows in the recordings | 186,338 | 62,126 |
| Removed: shorter than full length (end of file or a gap) | 24 | 23 |
| Removed: missing samples | 0 | 0 |
| Removed: no annotated samples | 68,538 | 21,964 |
| **Kept (labelled)** | **117,776** | **40,139** |
| of which partly annotated | 3,151 | 3,006 |
| of which with more than one label | 2 | 89 |

**Label distribution (10-s windows):** sleep 121.3 h (37.1%), sedentary 132.8 h (40.6%), light 53.4 h (16.3%),
MVPA 19.7 h (6.0%); 327.2 labelled hours in total.

**Time alignment.** With 10-s windows the correlation between ENMO and annotated intensity peaked at exactly zero
lag for 12 of the 20 participants and within ±30 s for 18 (median Spearman correlation at zero lag 0.669). The
other two, P020 (peak at -610 s) and P118 (peak at +720 s), have broad, flat curves: the correlation at the peak
is only slightly higher than at zero (0.422 against 0.362, and 0.665 against 0.639). Without the camera images I
cannot tell whether this is a real clock offset, so I kept them and ran a sensitivity check without them (below).

### Classification

10-second windows, the benchmark's setting (estimate and 95% participant-bootstrap interval):

| Model | Macro F1 | Cohen's kappa | MCC | Balanced accuracy |
|---|---|---|---|---|
| Logistic regression | 0.596 (0.547, 0.647) | 0.501 (0.464, 0.551) | 0.512 (0.478, 0.559) | 0.622 (0.587, 0.672) |
| Random forest | 0.627 (0.566, 0.681) | 0.571 (0.518, 0.621) | 0.576 (0.527, 0.625) | 0.606 (0.557, 0.656) |
| RF + mode filter (5 windows) | 0.658 (0.593, 0.716) | 0.624 (0.568, 0.677) | 0.630 (0.578, 0.681) | 0.635 (0.584, 0.688) |
| RF + HMM | 0.698 (0.623, 0.760) | 0.680 (0.622, 0.736) | 0.685 (0.631, 0.739) | 0.681 (0.624, 0.738) |

30-second windows:

| Model | Macro F1 | Cohen's kappa | MCC | Balanced accuracy |
|---|---|---|---|---|
| Logistic regression | 0.629 (0.578, 0.680) | 0.550 (0.509, 0.598) | 0.555 (0.518, 0.601) | 0.649 (0.612, 0.693) |
| Random forest | 0.666 (0.604, 0.718) | 0.640 (0.593, 0.687) | 0.642 (0.598, 0.690) | 0.648 (0.601, 0.698) |
| RF + mode filter (5 windows) | 0.703 (0.635, 0.761) | 0.708 (0.655, 0.753) | 0.710 (0.659, 0.755) | 0.684 (0.633, 0.739) |
| RF + HMM | 0.732 (0.659, 0.796) | 0.752 (0.699, 0.794) | 0.754 (0.704, 0.795) | 0.718 (0.664, 0.779) |

Per-class F1, 10-second windows:

| Model | Sleep | Sedentary | Light | MVPA |
|---|---:|---:|---:|---:|
| Logistic regression | 0.794 | 0.587 | 0.554 | 0.451 |
| Random forest | 0.800 | 0.738 | 0.583 | 0.385 |
| RF + mode filter (5 windows) | 0.830 | 0.777 | 0.622 | 0.402 |
| RF + HMM | 0.856 | 0.813 | 0.681 | 0.443 |

What I take from this:

* Temporal smoothing helps a lot. The HMM raised macro F1 from 0.627 to 0.698 and kappa from 0.571 to 0.680
  with 10-s windows, more than the simple mode filter did.
* MVPA is the hardest class (F1 0.443 with RF + HMM). In the confusion matrix (Figure 3) two thirds of MVPA
  windows are predicted as light activity, and about a fifth of sleep windows are predicted as sedentary.
* 30-s windows scored higher than 10-s windows. The two settings are not a clean comparison: the label of a
  30-s window is a majority over a longer span, and the 5-window mode filter covers 2.5 minutes instead of 50
  seconds. GroupKFold also assigned some participants to different folds at the two window lengths.
* Leaving out P020 and P118 (the two participants flagged by the alignment check) changed RF + HMM from 0.698 to
  0.707 macro F1 and from 0.680 to 0.689 kappa, so they do not drive the results.

### Comparison with the published benchmark

| | Macro F1 | Cohen's kappa |
|---|---|---|
| Random forest, this project | 0.627 | 0.571 |
| Random forest, Chan et al. (2024) | 0.711 | 0.665 |
| RF + HMM, this project | 0.698 | 0.680 |
| RF + HMM, Chan et al. (2024) | 0.789 | 0.772 |

Published values are from Chan et al. (2024), Table 5(a) (4-class intensity, 10-s windows, test set P101 to P151).
My scores are lower. The likely reasons are that each of my models was trained on 16 people rather than 100, my
forest is smaller (300 trees against a balanced random forest with 3,000) and untuned, and my features are similar
to theirs but not the same. The evaluation designs also differ (5-fold grouped cross-validation on 20 people
against one held-out test set of 51), so the numbers are comparable in kind but not directly. The pattern is the
same as in the paper: the HMM adds roughly 0.07 to 0.11 to both metrics.

## Figures

![One participant's recording](figures/fig1_participant_day.png)

**Figure 1.** One recording (P012): 1-minute mean ENMO (top, symmetric-log axis) and the label of each 10-s window
(bottom). The clock times are as stored in the file, which were shifted for anonymisation.

![Label distribution](figures/fig2_label_distribution.png)

**Figure 2.** Labelled time per class over the 20 participants (left), and each participant's share of their own
labelled time in each class (right; black line = median).

![Confusion matrix](figures/fig3_confusion_rf_hmm_w10.png)

**Figure 3.** Confusion matrix for RF + HMM, 10-s windows, pooled over the 5 test folds, as a percentage of each
true class.

![Effect of smoothing](figures/fig4_smoothing_effect_w10.png)

**Figure 4.** Macro F1 and Cohen's kappa for each participant (grey) and the median over participants (orange),
10-s windows.

## Limitations

* 20 of 151 participants, and 16 people per training set. The intervals are wide for this reason, and the
  results would probably improve with more training data.
* No hyperparameter tuning, a smaller forest than the benchmark's, and no deep-learning models.
* The non-wear step could not really be tested, because the released data do not seem to contain non-wear
  periods.
* The alignment check uses activity intensity as a proxy and can only pick up offsets of the order of minutes.
  It cannot show that individual labels are right.
* The HMM and the mode filter treat each participant's labelled windows as one sequence and join across
  unlabelled periods, as the benchmark does.
* Window labels are a majority vote. 3,151 of the kept 10-s windows are only partly annotated.

## Repository layout

```
notebooks/capture24_analysis.ipynb   the full analysis, with outputs from the last run
src/capture24_har/
    io_qc.py       loading, QC checks, non-wear, windowing, alignment check
    features.py    window features
    models.py      random forest, HMM smoother, mode filter, metrics and bootstrap
    evaluate.py    participant-grouped cross-validation and summaries
    pipeline.py    per-participant processing (also runnable from the command line)
    plots.py       figures
results/            summary tables written by the notebook (no raw data)
figures/            figures written by the notebook
tests/              small tests on made-up arrays
```

## References and credit

* Chan, S., Yuan, H., Tong, C., Acquah, A., Schonfeldt, A., Gershuny, J. and Doherty, A. (2024). CAPTURE-24: A
  large dataset of wrist-worn activity tracker data collected in the wild for human activity recognition.
  *Scientific Data* 11, 1135. <https://doi.org/10.1038/s41597-024-03960-3>
* The CAPTURE-24 dataset on the Oxford University Research Archive, DOI 10.5287/bodleian:NGx0JOMP5 (CC BY 4.0).
* The benchmark code and the label dictionary are from the OxWearables group (Oxford Population Health):
  <https://github.com/OxWearables/capture24>. The non-wear rule follows their `actipy` package
  (<https://github.com/OxWearables/actipy>). No code from these repositories is copied here.
* Walmsley, R. et al. (2022). Reallocation of time between device-measured movement behaviours and risk of
  incident cardiovascular disease. *British Journal of Sports Medicine* 56(18), 1008.
  <https://doi.org/10.1136/bjsports-2021-104050> (source of the four-class scheme).
