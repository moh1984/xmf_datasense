# XMF on DataSense (CIC IIoT 2025): reproduction package

Code, per-split results and run logs for the paper *Temporal Context and Sensor-Log Contributions to IIoT Attack
Detection: A Capture-Grouped Evaluation on DataSense*.

XMF (cross-modal fusion) averages two regularized LightGBM experts: Expert A sees the current window's 64 network and
7 MQTT sensor-log features; Expert B also sees causal, label-free temporal context (rolling mean, rolling standard
deviation and first difference over a device's last three windows). The study compares it with thirteen adapted
baselines under row-level and capture-grouped evaluation.

## Data

DataSense is distributed by the Canadian Institute for Cybersecurity, University of New Brunswick
(https://www.unb.ca/cic/datasets/iiot-dataset-2025.html), under its own terms of use; it is not included here.
Put these processed files in one folder, for example `data/`:

```
attack_samples_10sec.csv  benign_samples_10sec.csv  attack_samples_1sec.csv  benign_samples_1sec.csv
```

## Setup

```
pip install -r requirements.txt
```

The reported runs used Python 3.13 on 2 CPU cores with 7 GB of memory and no GPU.

## Protocols

| Protocol | What it is | Script | Results |
|---|---|---|---|
| P1 (primary) | 3 × 5-fold purged capture-grouped CV with nested model selection, 10-s windows | `exp2.py` | `results2/res2_10s_nested.json` |
| P2 | single 5-fold capture-grouped CV, all baselines, ablations and TreeSHAP | `exp.py --protocol capture` | `results/res_10s_capture.json` |
| P3 | single stratified 70/10/20 row split | `exp.py --protocol row` | `results/res_10s_row.json` |
| P4a | attack-only task (benign removed), one purged 5-fold run | `exp2.py --attack_only 1` | `results2/res2_10s_attackonly.json` |
| P4b | 1-s windows, one purged 5-fold run | `exp2.py` on the 1-s files | `results2/res2_1s.json` |

`exp.py` (P2, P3) builds temporal streams from the capture session (`label_full`, `device_name`). `exp2.py` (P1, P4)
builds label-free device streams, split at recording gaps longer than `--gap_s` seconds. Both use only the current
and earlier windows.

## Reproducing the paper

The stored results in `results/`, `results2/` and `results3/` are what the paper reports. Analysis and figures can be
regenerated from them without retraining:

```
python analyze2.py results2    # summaries, corrected t-tests with Holm (Table 6), nested choices, first windows, curves
python analyze3.py             # robustness checks of Section 6.3
python report.py results/res_10s_capture.json results/res_10s_row.json results/res_1s_capture_merged.json
python make_figures.py         # Figures 3 and 4 (600 dpi PNG and PDF)
```

### Retraining from scratch

The run scripts write to `runs/` by default and never to the stored folders. This matters because `exp2.py` and
`exp3.py` resume from an existing results file: pointed at `results2/` or `results3/`, they would skip every split.
`exp.py` does not resume and overwrites its results file. To retrain everything from scratch, use a new output folder:

```
scripts/run_p2_p3.sh data runs/results      # P2, P3 and the 1-s P2 run (Table 4, Section 6.6); the 10-s P2 run alone takes ~65 min on 2 cores
scripts/run_all2.sh  data runs/results2     # P1, P4a, P4b, then analyze2.py (Tables 5-9, Section 6.4); P1 alone takes ~75 min
scripts/run_dl.sh    data runs/results2     # RW2 and RW3 with their published epoch budgets (Section 6.1)
python exp3.py data runs/results3           # robustness checks of Section 6.3, ~70 min
python analyze3.py runs/results3/res3_10s.json
```

Delete or rename an output folder to start that step again; leave it in place to resume an interrupted `exp2.py` or
`exp3.py` run. `data` is the folder that holds the four DataSense files.

| Paper item | Produced by | From |
|---|---|---|
| Table 1 | counts from the data files | — |
| Table 4 | `report.py` | `results/res_10s_capture.json`, `results/res_10s_row.json` |
| Tables 5–7, 9 | `analyze2.py` | `results2/res2_10s_nested.json`, `results2/res2_1s.json` |
| Table 6 | `analyze2.py` (upper block: nested XMF vs baselines; lower block: one-component comparisons) | `results2/res2_10s_nested.json` |
| Table 8 | confusion matrices (`cm`) of the first repetition, folds `r0f0`–`r0f4` | `results2/res2_10s_nested.json` |
| Figure 3 | `analyze2.py` → `make_figures.py` | `results2/probs_*/`, `results2/curves_*.json` |
| Figure 4, Section 6.6 | `exp.py` (`_shap` entries) → `make_figures.py` | `results/res_10s_capture.json`, `results/res_1s_capture_merged.json` |
| Section 6.3 robustness checks | `exp3.py` → `analyze3.py` | `results3/res3_10s.json`, `results3/analysis.txt` |
| Section 6.1 re-run | `exp.py` via `scripts/run_dl.sh` | `results2/res_10s_dlfull_capture.json` |

## Files

- `data.py`: loading, modality split (`network_*` vs `log_*`), cleaning, labels
- `features.py`: causal temporal context and TreeSHAP feature groups
- `nets.py`: PyTorch baselines (CNN, LSTM, CNN-LSTM, CKAN-AFG-style, late fusion, cross-attention fusion)
- `exp.py`: P2 and P3 (baselines, XMF, ablations, modality-grouped TreeSHAP)
- `exp2.py`: P1 and P4 (label-free streams, purging, repeated CV, nested selection, stored test probabilities)
- `analyze2.py`: summaries, Nadeau–Bengio corrected resampled t-tests, nested choices, first-window accuracy, FNR at fixed FPR
- `report.py`: markdown tables from `exp.py` results (mean ± population SD over folds)
- `exp3.py`, `analyze3.py`: robustness checks on the P1 splits (equal temporal spacing for benign and attack streams,
  missing history encoded as NaN, Expert B alone, scores on later windows only)
- `make_figures.py`: Figures 3 and 4
- `results/`, `results2/`, `results3/`: per-split JSON results, stored test probabilities (`probs_*`) and run logs

## Notes on the stored results

- `results/res_1s_capture_merged.json` combines folds 0–2 of `res_1s_capture.json` (whose fold 3 was interrupted)
  with folds 3–4 of `res_1s_b_capture.json`, re-run after an environment restart on the same deterministic folds (seed 42).
- `results2/log_10s_nested.txt` was written by a resumed run: the first seven splits appear as `skip`, and their
  results are in `res2_10s_nested.json`.
- Attack-only task: there is no benign class, so FPR and FNR are undefined and stored as `null` in
  `results2/res2_10s_attackonly.json`. The FPR/FNR columns printed in `results2/log_10s_attackonly.txt` come from an
  earlier version of `exp.py` that took class 0 (bruteforce) as benign and are invalid; no threshold curves exist for
  this task. Macro-F1, MCC and accuracy were not affected.
- Statistics: `analyze2.py` reports Holm-adjusted p-values over the 28 paired tests of Table 6
  (`results2/table6_holm.json`). The robustness checks (`analyze3.py`), the 1-s study and the attack-only task are
  exploratory and unadjusted.
- Labels: 8 classes from `label2` (benign + 7 attack categories). Dropped columns: metadata, labels, timestamps and the
  list-valued IP, MAC, port and protocol columns.
- Seeds: 42 for P2–P4; 42, 43 and 44 for the three P1 repetitions.

## Author contributions (CRediT)

Conceptualization, M.A. and M.B.; methodology, M.A., M.B. and L.A.S.; software, M.A. and M.Az.; validation, M.Az. and L.A.S.; formal analysis, M.A. and M.B.; investigation, M.A.; resources, M.B. and L.A.S.; data curation, M.A.; writing—original draft preparation, M.A. and M.B.; writing—review and editing, M.A., M.Az. and L.A.S.; visualization, M.Az.; supervision, M.B.; project administration, M.A. All authors have read and agreed to the published version of the manuscript. (M.A. = Mohammad Alkhazaleh; M.B. = Mahmoud Baklizi; M.Az. = Musab Alzghoul; L.A.S. = Loui Al Sardy.)

## Citation

The author and citation metadata for this reproduction package are provided in [`CITATION.cff`](CITATION.cff).
The associated manuscript is *Temporal Context and Sensor-Log Contributions to IIoT Attack Detection: A Capture-Grouped Evaluation on DataSense*.
Publication identifiers will be added when available.

## Licence

MIT (see `LICENSE`). The DataSense data are not covered by this licence.
