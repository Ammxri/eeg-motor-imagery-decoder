# EEG Motor-Imagery Decoder

[![CI](https://github.com/Ammxri/eeg-motor-imagery-decoder/actions/workflows/ci.yml/badge.svg)](https://github.com/Ammxri/eeg-motor-imagery-decoder/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ammxri/eeg-motor-imagery-decoder/blob/main/notebooks/01_mi_decoding.ipynb)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

📘 **[Learning and Rebuild Guide, Part 1 (PDF, 105 pages)](https://github.com/Ammxri/eeg-motor-imagery-decoder/releases/download/v1.0.0/Motor-Imagery-EEG-Decoder-Guide-Part-1.pdf)**
– the big picture, neurophysiology, setup, data and preprocessing, step by step (tags `step-01` to `step-03`,
written for release v1.0.0).

📘 **[Parts 2 and 3 on Gumroad](https://bvbahad.gumroad.com/l/eeg-mi-guide)** – CSP, LDA/SVM, EEGNet and the
statistics (Part 2, tags `step-04` to `step-10`), then leave-one-subject-out, pseudo-online, idle detection, the demo,
pre-processing choices, a Riemannian baseline and per-subject stability (Part 3, tags `step-11` to `step-15`).

**Decoding imagined left- vs. right-hand movements from EEG with a classical band-pass → CSP → LDA/SVM pipeline,
compared with EEGNet, evaluated within subjects with nested cross-validation, permutation tests and group
statistics on two public datasets.** Then the harder questions: how well does it work on people it has never seen,
compared with published numbers; what happens when the recordings arrive as a live stream; can it tell when nobody
wants to steer; a short closed-loop demo; do other pre-processing choices or a Riemannian classifier change the
picture; and do the same people stay above chance when the folds are reshuffled.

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

## Honest test: new people and published numbers

The tables above train and test on the same person. A BCI that a new user can pick up without a calibration session
has to work on people it has never seen. **Leave-one-subject-out (LOSO)** trains on all other subjects and tests on
every trial of the held-out one (`python -m mi_decoder loso --dataset <name> --mode full`). EEGNet on dataset A uses
five folds over subjects instead of one network per subject (every subject is still tested by a network that never
saw it; `metadata.eegnet_split` in `summary.json`).

| Dataset | Protocol | Model | LOSO accuracy | Median | Subjects above chance | Group p |
|---|---|---|---|---|---|---|
| A | ours (1–2 s, 8–30 Hz) | CSP + LDA | 0.582 ± 0.114 | 0.556 | 34 / 106 | < 0.001 |
| A | ours (1–2 s, 8–30 Hz) | CSP + SVM | 0.580 ± 0.113 | 0.556 | 28 / 106 | < 0.001 |
| A | ours (1–2 s, 8–30 Hz) | EA + CSP + LDA | 0.652 ± 0.132 | 0.644 | 56 / 106 | < 0.001 |
| A | ours (1–2 s, 8–30 Hz) | EEGNet | 0.579 ± 0.097 | 0.578 | 29 / 106 | < 0.001 |
| A | as Wang 2020 (0–3 s, broadband) | CSP + LDA | 0.518 ± 0.076 | 0.517 | 8 / 106 | 0.015 |
| A | as Wang 2020 (0–3 s, broadband) | EA + CSP + LDA | 0.676 ± 0.122 | 0.674 | 68 / 106 | < 0.001 |
| A | as Wang 2020 (0–3 s, broadband) | EEGNet | 0.827 ± 0.118 | 0.844 | 99 / 106 | < 0.001 |
| B | ours (0.5–2.5 s, 8–30 Hz) | CSP + LDA | 0.611 ± 0.141 | 0.552 | 5 / 9 | 0.004 |
| B | ours (0.5–2.5 s, 8–30 Hz) | CSP + SVM | 0.602 ± 0.108 | 0.573 | 6 / 9 | 0.002 |
| B | ours (0.5–2.5 s, 8–30 Hz) | EA + CSP + LDA | 0.703 ± 0.111 | 0.663 | 9 / 9 | 0.002 |
| B | ours (0.5–2.5 s, 8–30 Hz) | EEGNet | 0.698 ± 0.141 | 0.729 | 8 / 9 | 0.004 |
| B | as He & Wu 2020 (session 1, 0.5–3.5 s) | CSP + LDA | 0.674 ± 0.157 | 0.646 | 5 / 9 | 0.004 |
| B | as He & Wu 2020 (session 1, 0.5–3.5 s) | EA + CSP + LDA | 0.694 ± 0.119 | 0.681 | 8 / 9 | 0.002 |

"Subjects above chance": accuracy above the binomial threshold for that subject's number of trials (p < 0.05).
**EA + CSP + LDA** adds Euclidean alignment (He & Wu, 2020): every subject's trials are whitened with that subject's
own mean covariance. This needs unlabelled trials of the new user, i.e. a short recording without labels; it is
reported separately and never mixed with the calibration-free models.

The same subjects, within-subject vs. LOSO (paired Wilcoxon):

* A, CSP + LDA: +0.011 with LOSO (55 subjects better, 50 worse; p = 0.354)
* A, CSP + SVM: +0.019 with LOSO (63 subjects better, 42 worse; p = 0.057)
* A, EEGNet: +0.054 with LOSO (74 subjects better, 31 worse; p < 0.001)
* B, CSP + LDA: -0.174 with LOSO (0 subjects better, 8 worse; p = 0.008)
* B, CSP + SVM: -0.159 with LOSO (0 subjects better, 9 worse; p = 0.004)
* B, EEGNet: -0.036 with LOSO (4 subjects better, 5 worse; p = 0.496)

**Published numbers on the same public data** (`python -m mi_decoder compare`; source, page or table and the
protocol differences that remain are listed in [`results/literature_comparison.md`](results/literature_comparison.md)):

| Dataset | Evaluation | Published model | Metric | Published | Ours (run, model, n) | Δ |
|---|---|---|---|---|---|---|
| physionet | across subjects (5-fold over subjects) | EEGNet | accuracy | 0.824 | 0.827 (`physionet/loso-wang2020-full`, eegnet, n = 106) | +0.003 |
| physionet | across subjects (5-fold over subjects) | EEGNet | accuracy | 0.799 | 0.579 (`physionet/loso-full`, eegnet, n = 106) | -0.220 |
| physionet | across subjects (five 80/20 splits by subject) | CNN (Dose et al.) | accuracy | 0.801 | 0.827 (`physionet/loso-wang2020-full`, eegnet, n = 106) | +0.026 |
| physionet | within subject (MOABB within-session CV) | CSP family (mean of several CSP pipelines) | accuracy | 0.604 | 0.570 (`physionet/full`, csp_lda, n = 106) | -0.034 |
| physionet | within subject (MOABB within-session 5-fold) | CSP + LDA | roc_auc | 0.657 | 0.586 (`physionet/full`, csp_lda, n = 106) | -0.071 |
| physionet | within subject (MOABB within-session 5-fold) | EEGNet-8,2 | roc_auc | 0.596 | 0.525 (`physionet/full`, eegnet, n = 106) | -0.071 |
| bnci2014_001 | leave one subject out | CSP + LDA | accuracy | 0.677 | 0.674 (`bnci2014_001/loso-hewu2020-full`, csp_lda, n = 9) | -0.004 |
| bnci2014_001 | leave one subject out | EA + CSP + LDA | accuracy | 0.735 | 0.694 (`bnci2014_001/loso-hewu2020-full`, ea_csp_lda, n = 9) | -0.042 |
| bnci2014_001 | leave one subject out | deep networks (mean of EEGNet, DeepNet, ShallowNet) | accuracy | 0.689 | 0.698 (`bnci2014_001/loso-full`, eegnet, n = 9) | +0.008 |
| bnci2014_001 | across sessions (train session 1, test session 2) | CSP + LDA | accuracy | 0.780 | 0.785 (`bnci2014_001/full`, csp_lda, n = 9) | +0.005 |

What the comparison says:

* **Where the protocol is close, we land on the published numbers.** CSP + LDA with LOSO on dataset B:
  0.674 vs. 0.677 (He & Wu). CSP + LDA across sessions:
  0.785 vs. 0.780 (Lotte & Guan). EEGNet with LOSO on B:
  0.698 vs. 0.689 (Junqueira et al., mean of three networks). EEGNet
  across PhysioNet subjects: 0.827 vs. 0.824 (Wang et al.). This makes a
  gross error unlikely: a leak from test into training data would push our numbers clearly above the published ones.
* **The largest gap under a close protocol is Euclidean alignment on B**:
  0.694 vs. 0.735. With 9 subjects the standard
  error of our mean is about 0.04, so the gap is about one standard error. The remaining
  protocol difference (causal vs. zero-phase filter) does not obviously explain it; we did not chase it further.
* **The 0.83 on PhysioNet needs a caveat.** It uses the first 3 s
  after the cue without a band-pass filter. On the same subjects with our 1–2 s, 8–30 Hz window EEGNet reaches
  0.579. Dose et al. report that the filters their network learned on
  this data look like muscle and eye artefacts. Part of the 0.83
  may therefore come from eye or muscle activity in the seconds after the cue rather than from the motor cortex. We
  have not tested this (for example by removing eye components first), so it stays open. The 1-s Wang row
  (0.799 vs. 0.579) is not comparable for the same reason: their window
  position is not stated and their signal is broadband.
* CSP + LDA on the broadband 3-s signal falls to 0.518. Without a
  band-pass filter the variance CSP works on is dominated by slow, large signals that differ from person to person;
  per-subject alignment removes much of that and lifts it to 0.676.
* The MOABB within-subject values are 0.03–0.07 above ours. MOABB uses whole 3-s trials; we use a 1-s window.
* **Whether LOSO costs accuracy depends on how much data one person has.** In dataset A (~45 trials per person) the
  105 other subjects are worth more than a person's own few trials: LOSO is on par for CSP
  (+0.011) and better for EEGNet
  (+0.054). In dataset B (144 trials per person, from
  another day) LOSO costs CSP + LDA 0.17 and EEGNet only
  0.04 (p = 0.496).
  Alignment closes most of the CSP gap: 0.703 with EA vs.
  0.785 within subject.
* **For a new user without any data from them**, CSP + LDA beats chance for 5 of
  9 subjects in B and 34 of 106 in A. A short
  unlabelled recording for alignment raises that to 9 of 9 and
  56 of 106.

<p align="center">
  <img src="results/figures/literature_comparison.png" width="760" alt="Our accuracies next to the published values">
</p>

## Pseudo-online: the recordings as a live stream

`python -m mi_decoder online --mode full` replays dataset B as if it came from an amplifier. Decoders are calibrated
on day 1 (CSP + LDA on 1-s windows; cross-validated window accuracy 0.69). Day 2 then arrives run by run in
40-ms packets: the stream is filtered causally (Butterworth band-pass 8-30 Hz, order 4, causal), the last 1 s are kept in a
ring buffer and P(right) is updated every 100 ms. Tests check that the stream produces exactly the same signal
for any packet size and never uses a future sample.

* **Accuracy:** the mean output 1–4 s after the cue decides a trial: 0.771 ± 0.153 over
  9 subjects (offline with a zero-phase filter and a fixed window: 0.785). A single output is
  right most often 1.5 s after the cue (0.768).
* **Latency:** one packet takes 1.0 ms to process (median; 99th percentile 2.2 ms), far below the
  100-ms update step. The delay that matters comes from the signal processing: the causal filter delays the
  12-Hz mu rhythm by 53 ms, and a 1-s window looks on average 500 ms into the past.
* **Drift:** over the six runs of day 2 the accuracy goes from 0.83 to 0.69 (-0.026 per run), and the
  output at rest, before the cue, is not centred: mean P(right) − 0.5 lies between +0.07 and +0.12 per run.
  A decoder calibrated once does not stay calibrated.

<p align="center">
  <img src="results/bnci2014_001/online-full/figures/online.png" width="900" alt="Online accuracy over the trial, latency per packet, drift over the runs">
</p>

## Idle detection: knowing when nobody wants to steer

A left/right decoder answers "left" or "right" all the time, also while the user rests. A second CSP + LDA model,
trained on day 1 to tell imagery (0.5–4 s after the cue) from rest (before the cue and after the trial),
gates the first one: a command is issued only while its smoothed P(control) has stayed above a threshold for
3 updates (0.3 s). The detector itself is weak: balanced accuracy on day 1 (cross-validated over
trials, chance 0.5) is 0.63; rest and imagery are much harder to tell apart with CSP than left and right.
`python -m mi_decoder idle --mode full`, 9 subjects, day 2:

| | Without gate | With gate (threshold 0.8) |
|---|---|---|
| Share of rest time in which commands are issued | 100 % | 23 % |
| False activations (gate opens during rest) per minute of rest | – | 5.2 |
| Trials in which the gate opens during imagery | 100 % | 89 % |
| Time from cue to the first command (median) | immediate | 1.25 s |
| Commands in the cued direction while the gate is open | – | 71 % |

The gate removes about 77 % of the unintended commands, but 5.2 false activations per minute of rest are far
too many for practical use. The operating curve shows the trade-off: a stricter threshold lowers false activations
and misses more trials.

<p align="center">
  <img src="results/bnci2014_001/idle-full/figures/idle.png" width="900" alt="Operating curve of the idle detector and an example run with the gate">
</p>

## Closed-loop demo

<p align="center">
  <img src="results/demo/closed_loop_demo_preview.gif" width="640" alt="A ball moved left or right by the decoded EEG; the gate decides whether it moves at all">
</p>

`python -m mi_decoder demo` calibrates on day 1 of subject 3 (dataset B), replays run 1 of day 2 through the
gated decoders and moves a ball: right when P(right) is high, left when it is low, and not at all while the gate is
closed. The ball returns to the centre at every cue; touching the cued target is a hit. Full video (60 s):
[`results/demo/closed_loop_demo.mp4`](results/demo/closed_loop_demo.mp4). In the whole run: 15 hits, 1 miss,
8 trials without reaching a target.

This is a replay of a recording: the participant never saw this ball, so it shows that the processing chain works
in real time, not how well someone could control it with feedback.

## Pre-processing choices and a Riemannian baseline

A [reader on r/BCI](https://www.reddit.com/r/BCI/comments/1ykoucv/free_stepbystep_guide_rebuilding_a_motorimagery/)
asked how the band-pass and notch were chosen, how artefacts are handled before epoching, and how CSP + LDA
compares with Riemannian geometry on the same splits. `python -m mi_decoder variants --dataset <dataset> --mode full`
answers with measurements: it keeps the subjects, trials and outer folds of the main run, changes one pre-processing
step at a time and evaluates CSP + LDA, MDM (minimum distance to the Riemannian class means) and tangent space +
logistic regression (pyRiemann, OAS-shrunk covariances, no tuning). CSP + LDA with the default pre-processing
reproduces the main table subject by subject (largest difference below 0.0001, the rounding of
the CSV files).

| Pre-processing | A: CSP + LDA | A: MDM | A: TS + LR | B: CSP + LDA | B: MDM | B: TS + LR |
|---|---|---|---|---|---|---|
| 8–30 Hz (main run) | 0.570 | 0.510 | 0.570 | 0.785 | 0.773 | 0.802 |
| + notch at the mains frequency | 0.570 | 0.510 | 0.570 | 0.785 | 0.773 | 0.802 |
| 4–40 Hz | 0.544 * | 0.498 | 0.566 | 0.728 | 0.743 | 0.745 |
| 8–13 Hz (mu only) | 0.551 | 0.534 | 0.568 | 0.734 | 0.740 | 0.738 |
| 13–30 Hz (beta only) | 0.556 | 0.506 | 0.559 | 0.764 | 0.789 | 0.802 |
| + ICA, eye components removed | 0.576 | 0.512 | 0.572 | 0.775 | 0.770 | 0.789 |
| + EOG regression | – | – | – | 0.785 | 0.772 | 0.794 |
| + outlier training trials dropped | 0.573 | 0.517 | 0.570 | 0.786 | 0.774 | 0.800 |

Mean accuracy over 106 (A) and 9 (B) subjects. \* = differs from the 8–30 Hz row of the same model in a paired
two-sided Wilcoxon test across subjects, Holm-corrected over all 18 (A) or 21 (B) variant comparisons, p < 0.05.
Every variant changes one thing in front of the epoching (band, notch, ICA, EOG regression) or drops training
trials whose peak-to-peak amplitude lies more than 3 robust SDs above the fold's median; test trials are never
dropped.

* **Notch:** the mains peak stands out of the raw spectrum by a median of 7 dB in A (up to 44 dB) and
  11 dB in B, but the 8–30 Hz FIR filter already attenuates 60 Hz by 98 dB (A) and 50 Hz by
  69 dB (B). An extra notch is redundant here; it matters only for wide-band features.
* **Artefacts:** ICA removed a median of 1 (A, Fp1/Fp2 as stand-in for EOG) and 1 (B) eye
  components per subject; the outlier rule dropped a median of 0.0 % (A) and 0.7 % (B) of the training
  trials. Blinks are slow and mostly below 8 Hz, so the band-pass removes most of them already.
* **Riemannian models**, difference to CSP + LDA with the default pre-processing:
  * TS + LR in A: -0.001, Holm p = 1.000, better for 48 and worse for 57 of 106 subjects
  * TS + LR in B: +0.017, Holm p = 1.000, better for 6 and worse for 3 of 9 subjects
  * MDM in A: -0.061, Holm p < 0.001, better for 29 and worse for 73 of 106 subjects; over the group not distinguishable from chance (p = 0.588)
  * MDM in B: -0.012, Holm p = 1.000, better for 4 and worse for 4 of 9 subjects

  Tangent space + logistic regression is as good as CSP + LDA without any tuning. MDM weighs all directions of the
  covariance equally; with 64 channels and short trials in A, the many uninformative directions drown the few that
  carry the ERD.

<p align="center">
  <img src="results/physionet/variants-full/figures/variants.png" width="900" alt="Accuracy change per subject for every pre-processing variant and model, dataset A">
</p>
<p align="center">
  <img src="results/bnci2014_001/variants-full/figures/riemann_vs_csp.png" width="640" alt="MDM and TS + LR against CSP + LDA per subject, dataset B">
</p>

## Do the same people stay above chance?

A reader asked whether the 26 subjects above chance in dataset A are the same people when the seed changes or the
folds are reshuffled. `python -m mi_decoder stability --dataset <dataset> --mode full` repeats the per-subject
permutation test (CSP + LDA, p < 0.05). Short answer: the number is stable, the list only partly.

| Dataset A | Subjects above chance (of 106) | Of the main run's 26 |
|---|---|---|
| Main run (one fold seed, 200 permutations) | 26 | 26 |
| 20 new fold seeds, 1000 permutations | 20–29, mean 24.6 | 19–25, mean 21.1 |
| 5 new sets of 200 permutations | 26–27 | 25–26 |
| Train on two runs, test on the third | 27 | 21 |

* **Who is stable:** 11 of the 26 pass with all 20 new fold seeds, 15 with some of them. Of the other 80
  subjects, 57 never pass and 23 pass at least once. About 5 of 106 would pass by luck alone.
* **Why:** with 45 trials per subject, the accuracy of one person typically spans 22 points between the best and the
  worst of the 20 shuffles.
* **New folds are not new data.** The accuracy in one run correlates with the accuracy in another run at only
  r = 0.41; the mean over three runs reaches a reliability of 0.68. A single "above chance" label for a
  subject in the middle should not be trusted; the group result and the strongest subjects can be.
* **Dataset B** (144 trials per day): cross-validated within one day, 7 of 9 subjects pass with all 20 fold seeds on day 1
  and 7 of 9 on day 2. With the days swapped (train on day 2, test on day 1), 8 of 9 stay above chance.
* **Check:** the repeated main run gives the same accuracy for every subject. In dataset A,
  47 p-values are larger than in the main run (by at most 0.11), because scikit-learn's permutation test misses
  ties that differ only by a rounding error. None of them crosses 0.05, so the 26 subjects stay the same.

<p align="center">
  <img src="results/physionet/stability-full/figures/kfold.png" width="800" alt="Accuracy range over 20 fold shuffles and number of significant shuffles per subject, dataset A">
</p>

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
python -m mi_decoder loso --dataset physionet --mode full       # leave-one-subject-out (--protocol wang2020)
python -m mi_decoder compare                                   # our numbers next to the published ones
python -m mi_decoder online --mode full                        # pseudo-online replay of dataset B
python -m mi_decoder idle --mode full                          # idle detection (rest vs. control gate)
python -m mi_decoder demo                                      # closed-loop demo video
python -m mi_decoder variants --dataset physionet --mode full  # pre-processing variants, MDM and TS + LR
python -m mi_decoder stability --dataset physionet --mode full # same subjects with other folds and seeds?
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
  cross_subject.py          leave-one-subject-out, Euclidean alignment, literature protocols
  literature.py             comparison with configs/published.yaml
  online.py                 causal filter, ring buffer, streaming decoder, replay, latency and drift
  idle.py                   rest-vs-control detector, gate, operating curve
  demo.py                   closed-loop demo video
  variants.py               pre-processing variants and Riemannian models on the main run's folds
  stability.py              per-subject significance with other folds, label shuffles and data splits
  plots.py                  figures
  reference.py              reproduction of the official MNE CSP example (plausibility check)
  __main__.py               command line
configs/published.yaml      published values with source, location in the paper and protocol differences
notebooks/01_mi_decoding.ipynb   narrative walk-through (quick mode)
tests/                      unit tests on synthetic data, leakage test, integration test on subject 1
results/<dataset>/<mode>/   metrics_per_subject.csv, model_comparison.csv, hyperparameters.csv,
                            time_resolved_accuracy.csv, excluded_subjects.csv, summary.json, figures/
results/<dataset>/loso-*/   leave-one-subject-out per protocol; online-*/, idle-*/ for dataset B
results/<dataset>/variants-*/  pre-processing variants and Riemannian models
results/<dataset>/stability-*/ every subject tested again with new folds, shuffles and data splits
results/demo/               demo video, preview, frames and summary
docs/umsetzung/             requirements matrix, decisions and progress log (German)
```

## Limitations

* **Few trials per subject:** dataset A has about 45 trials per subject, so single-subject accuracies are noisy
  (by chance alone, 0.64 is reached in 5 % of cases). EEGNet in particular has only about 36 training
  trials per fold.
* **Replay, not a live BCI:** the main tables use epochs cut around known cues and a non-causal filter. The
  pseudo-online part streams the same recordings causally, but no participant ever saw the decoder's output, so
  nothing here shows how well someone could control it with feedback.
* **Idle detection is not good enough yet:** with the default threshold the gate still opens several times per
  minute of rest; it shows the problem and the trade-off, not a solution.
* **Variants one at a time:** every pre-processing variant changes a single step; combinations (e.g. a wider band
  together with ICA) and tuned Riemannian models were not tested. Dataset A has no EOG electrodes, so ICA there
  uses the frontal EEG channels Fp1/Fp2 to find eye components and EOG regression is not run.
* **No clinical claim:** research and learning demonstration on public data from healthy participants; not a
  medical device.
* **Large differences between subjects:** many subjects stay at chance ("BCI inefficiency"); the group statistics
  above hide this spread, the per-subject figure shows it.
* **Cross-subject without fine-tuning:** LOSO trains one model on everyone else; the only adaptation is Euclidean
  alignment. Published comparisons differ in details that are listed next to every number.
* **Broadband results are not checked for artefacts:** the 0.83
  with the Wang 2020 protocol uses unfiltered 3-s trials; whether eye or muscle activity contributes was not tested.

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
* He, H., & Wu, D. (2020). Transfer learning for brain–computer interfaces: a Euclidean space data alignment
  approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399–410. doi:10.1109/TBME.2019.2913914
* Lotte, F., & Guan, C. (2011). Regularizing common spatial patterns to improve BCI designs: unified theory and new
  algorithms. *IEEE Transactions on Biomedical Engineering*, 58(2), 355–362. doi:10.1109/TBME.2010.2082539
* Further sources of the published numbers (Wang et al. 2020; Dose et al. 2018; Chevallier et al. 2024; Junqueira
  et al. 2024; Vasques et al. 2026) are listed with page and table in
  [`results/literature_comparison.md`](results/literature_comparison.md).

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
