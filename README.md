# EEG Motor-Imagery Decoder

[![CI](https://github.com/Ammxri/eeg-motor-imagery-decoder/actions/workflows/ci.yml/badge.svg)](https://github.com/Ammxri/eeg-motor-imagery-decoder/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ammxri/eeg-motor-imagery-decoder/blob/main/notebooks/01_mi_decoding.ipynb)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Decoding imagined left- vs. right-hand movements from EEG with a classical band-pass → CSP → LDA/SVM pipeline,
compared with EEGNet, evaluated within subjects with nested cross-validation, permutation tests and group
statistics on two public datasets.**

## Results

All numbers below are produced by `python -m mi_decoder run --dataset <name> --mode full` and stored in
[`results/`](results/). Chance level is 0.5; p-values are from a one-sided Wilcoxon signed-rank test of the
per-subject accuracies against 0.5.

**Dataset A – PhysioNet EEGMMIDB**, imagined left vs. right fist (runs 4, 8, 12), 106 subjects,
~45 trials per subject, 5-fold cross-validation within each subject:

| Model | Accuracy (mean ± SD) | Median | Balanced acc. | Cohen's κ | ROC-AUC | Group p |
|---|---|---|---|---|---|---|
| CSP + LDA (baseline) | 0.570 ± 0.136 | 0.533 | 0.571 | 0.141 | 0.586 | < 0.001 |
| CSP + SVM (main, nested CV) | 0.561 ± 0.136 | 0.533 | 0.563 | 0.125 | 0.581 | < 0.001 |
| EEGNet | 0.525 ± 0.070 | 0.524 | 0.527 | 0.052 | 0.525 | < 0.001 |

* Subjects above chance in a per-subject permutation test (CSP + LDA, 200
  permutations, p < 0.05): **26 of 106**
  (25 %). With ~45 trials a
  single subject needs ≥ 0.64 accuracy to beat chance at p < 0.05.
* Sanity check: the official MNE CSP example (subject 1, hands vs. feet) is reproduced with
  0.922 (documented: 0.922).
* Excluded automatically: S088 (session_0: sampling rate 128 Hz instead of 160 Hz); S092 (session_0: sampling rate 128 Hz instead of 160 Hz); S100 (session_0: sampling rate 128 Hz instead of 160 Hz).

**Dataset B – BCI Competition IV 2a (BNCI2014_001)**, left vs. right hand, 9 subjects, trained on
session 1 and tested on session 2 (recorded on another day, ~144 test trials each):

| Model | Accuracy (mean ± SD) | Median | Balanced acc. | Cohen's κ | ROC-AUC | Group p |
|---|---|---|---|---|---|---|
| CSP + LDA (baseline) | 0.785 ± 0.134 | 0.771 | 0.785 | 0.571 | 0.856 | 0.002 |
| CSP + SVM (main, nested CV) | 0.761 ± 0.141 | 0.715 | 0.761 | 0.522 | 0.851 | 0.002 |
| EEGNet | 0.734 ± 0.184 | 0.694 | 0.734 | 0.468 | 0.781 | 0.004 |

Paired model comparisons across subjects (two-sided Wilcoxon signed-rank test on per-subject accuracy):

| Dataset | Comparison | Mean Δ accuracy | Subjects better (first / second) | p |
|---|---|---|---|---|
| A | CSP + LDA vs CSP + SVM | +0.009 | 52 / 45 | 0.182 |
| A | CSP + LDA vs EEGNet | +0.045 | 61 / 39 | 0.002 |
| A | CSP + SVM vs EEGNet | +0.036 | 55 / 43 | 0.014 |
| B | CSP + LDA vs CSP + SVM | +0.025 | 7 / 1 | 0.070 |
| B | CSP + LDA vs EEGNet | +0.052 | 6 / 3 | 0.285 |
| B | CSP + SVM vs EEGNet | +0.027 | 5 / 4 | 0.652 |

In short: the textbook baseline CSP + LDA is not beaten. The tuned SVM is on par with it, and EEGNet, trained on
about 36 trials per fold in dataset A, is significantly worse there;
with 144 training trials per subject in dataset B the gap is not significant.

<p align="center">
  <img src="results/physionet/full/figures/subject_accuracy.png" width="760" alt="Accuracy of every subject, sorted, with chance and significance lines">
</p>

<p align="center">
  <img src="results/physionet/full/figures/model_comparison.png" width="380" alt="Per-subject accuracy of every model">
  <img src="results/physionet/full/figures/psd_c3_c4.png" width="470" alt="Spectra at C3 and C4 per imagined hand">
</p>

More figures (filter response, ERD/ERS maps, CSP patterns, confusion matrix, decoding over time, EEGNet learning
curves) are in [`results/physionet/full/figures/`](results/physionet/full/figures/) and
[`results/bnci2014_001/full/figures/`](results/bnci2014_001/full/figures/).

## Method

```mermaid
flowchart LR
    A[Raw EEG<br/>EDF / MOABB] --> B[Average reference]
    B --> C[Zero-phase FIR<br/>band-pass 8–30 Hz]
    C --> D[Epochs around the cue<br/>X ∈ ℝ^C×T]
    D --> E{Outer split<br/>5-fold CV or session 1 → 2}
    E -->|training trials only| F[CSP<br/>log-variance features]
    F --> G[LDA]
    F --> H[StandardScaler + SVM<br/>inner GridSearchCV]
    E -->|training trials only| I[EEGNet<br/>early stopping on a<br/>validation split of the training fold]
    G & H & I --> J[Test trials:<br/>accuracy, balanced accuracy, κ, ROC-AUC]
    J --> K[Permutation test per subject<br/>Wilcoxon across subjects]
```

* **Pre-processing:** average reference; zero-phase FIR band-pass 8–30 Hz (mu and beta rhythms, `firwin`, not
  across run boundaries); epochs from −1 to 4 s around the cue, classified in 1.0–2.0 s (A) or 0.5–2.5 s (B).
  The filter is fixed, so applying it before the split does not leak information.
* **Features:** Common Spatial Patterns (MNE) with log-variance features. CSP, scaler and classifier live in one
  scikit-learn `Pipeline` and are refitted on every training fold; a test checks that no fit ever sees a test trial.
* **Models:** CSP + LDA with the settings of the MNE example (4 components); CSP + SVM with nested cross-validation
  over CSP components {2, 4, 6} × regularisation {none, Ledoit-Wolf} × kernel {linear, RBF} × C {0.1, 1, 10};
  EEGNet (braindecode) on the same epochs and folds.
* **Statistics:** metrics per fold averaged per subject; permutation test per subject; one-sided Wilcoxon against
  0.5 and paired Wilcoxon between models across subjects; binomial significance threshold for the plots.
* **Reproducibility:** pinned dependencies (`requirements*.lock`), seeds, run metadata (package versions, Git
  revision, timing) in every `summary.json`, CI with lint, tests (coverage ≥ 80 %) and the notebook.

## Quickstart

Three commands (Linux/macOS; a Windows variant follows):

```bash
git clone https://github.com/Ammxri/eeg-motor-imagery-decoder && cd eeg-motor-imagery-decoder
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.lock && pip install -e . --no-deps
python -m mi_decoder run --dataset physionet --mode quick
```

Windows PowerShell:

```powershell
git clone https://github.com/Ammxri/eeg-motor-imagery-decoder; cd eeg-motor-imagery-decoder
python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.lock; pip install -e . --no-deps
python -m mi_decoder run --dataset physionet --mode quick
```

`quick` uses 5 subjects (dataset A) or 3 subjects (B) and finishes in a few minutes on a laptop CPU; it reproduces
the committed files in `results/<dataset>/quick/`. `--mode full` runs every subject and reproduces the tables above
(measured: 43 min for A and 7 min for B on 16 logical CPU cores, EEGNet included). Data are
downloaded on first use (A ≈ 0.8 GB, B ≈ 0.7 GB) into `~/mne_data` or the folder in `MNE_DATA` (see `.env.example`).

Other commands:

```bash
python -m mi_decoder run --dataset bnci2014_001 --mode full   # dataset B
python -m mi_decoder run --dataset physionet --mode full --no-eegnet
python -m mi_decoder reference                                 # reproduce the official MNE CSP example only
pip install -r requirements-dev.lock && pytest                 # tests (some download subject 1)
```

**Google Colab:** open the notebook with the badge above and run the first cell; it clones the repository and
installs the package.

## Structure

```
configs/default.yaml        every parameter that influences a result
src/mi_decoder/
  data.py                   loading (PhysioNet via MNE, BNCI2014_001 via MOABB) and recording checks
  preprocessing.py          average reference, FIR band-pass, epochs
  features.py               CSP (MNE) and a step-by-step NumPy version of the textbook formulas
  models.py                 CSP+LDA, nested CSP+SVM, EEGNet
  evaluation.py             cross-validation, metrics, permutation and Wilcoxon tests, decoding over time
  pipeline.py               end-to-end run over all subjects, result files
  plots.py                  figures
  reference.py              reproduction of the official MNE CSP example (plausibility check)
  __main__.py               command line
notebooks/01_mi_decoding.ipynb   narrative walk-through (quick mode)
tests/                      unit tests on synthetic data, leakage test, integration test on subject 1
results/<dataset>/<mode>/   metrics_per_subject.csv, model_comparison.csv, hyperparameters.csv,
                            time_resolved_accuracy.csv, excluded_subjects.csv, summary.json, figures/
docs/umsetzung/             requirements matrix, decisions and progress log (German)
```

## Limitations

* **Few trials per subject:** dataset A has about 45 trials per subject, so single-subject accuracies are noisy
  (by chance alone, 0.64 is reached in 5 % of cases). EEGNet in particular has only about 36 training
  trials per fold.
* **Offline analysis:** epochs are cut around known cues and filtered with a non-causal filter; nothing here was
  run as a closed-loop, online BCI.
* **No clinical claim:** research and learning demonstration on public data from healthy participants; not a
  medical device.
* **Large differences between subjects:** many subjects stay at chance ("BCI inefficiency"); the group statistics
  above hide this spread, the per-subject figure shows it.
* **Within-subject only:** no cross-subject training or transfer learning; no models beyond the defined grids.

## References

* Gramfort, A. et al. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.
  doi:10.3389/fnins.2013.00267
* Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during
  imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8(4), 441–446.
* Blankertz, B., Tomioka, R., Lemm, S., Kawanabe, M., & Müller, K.-R. (2008). Optimizing spatial filters for robust
  EEG single-trial analysis. *IEEE Signal Processing Magazine*, 25(1), 41–56.
* Lawhern, V. J. et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer
  interfaces. *Journal of Neural Engineering*, 15(5), 056013.
* Haufe, S. et al. (2014). On the interpretation of weight vectors of linear models in multivariate neuroimaging.
  *NeuroImage*, 87, 96–110.
* Combrisson, E., & Jerbi, K. (2015). Exceeding chance level by chance: The caveat of theoretical chance levels in
  brain signal classification and statistical assessment of decoding accuracy. *Journal of Neuroscience Methods*,
  250, 126–136.

**Datasets**

* A: Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. doi:10.13026/C28G6P.
  Licence: Open Data Commons Attribution License v1.0. Recorded with BCI2000: Schalk, G., McFarland, D. J.,
  Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface
  (BCI) system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043. PhysioNet: Goldberger, A. L. et
  al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220; and Pollard, T. et al.
  (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. doi:10.1038/s44360-026-00096-z
* B: Tangermann, M. et al. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55.
  doi:10.3389/fnins.2012.00055. Licence: CC BY-ND 4.0. Loaded with MOABB (Jayaram & Barachant, 2018).

Raw data are never stored in this repository; they are downloaded by script.

## License

Code: [MIT](LICENSE). Please also cite the datasets above; see [`CITATION.cff`](CITATION.cff).
