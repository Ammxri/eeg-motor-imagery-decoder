"""Pre-processing choices and Riemannian classifiers on the folds of the main run.

Two questions that readers of the guide asked (step-14):

1. Do the pre-processing choices matter? The main run filters 8–30 Hz, uses no
   notch filter and removes no artefacts. Here one choice at a time is changed:
   other band edges, a notch at the mains frequency, ICA removal of eye
   components or regression on the EOG channels before epoching, and dropping
   high-amplitude training trials.
2. How do Riemannian classifiers compare with CSP + LDA? MDM and tangent space
   + logistic regression get exactly the same epochs and outer folds.

Subjects, trials and outer folds are those of ``python -m mi_decoder run``. CSP +
LDA in the ``default`` variant must therefore reproduce the main run's
per-subject accuracies; :func:`run_variants` checks this and stores the largest
difference.

Leakage. Band-pass and notch have no parameters estimated from data. ICA and
EOG regression have, but use no labels: for dataset B they are fitted on the
training day only; for dataset A (cross-validation inside one recording) ICA is
fitted on the whole recording, so unlabelled test trials help to shape the
unmixing. Trial
rejection happens inside each training fold. Test trials are never dropped,
so every variant is scored on the same test trials.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.utils.metaestimators import available_if

from mi_decoder import plots
from mi_decoder.config import Config, DatasetConfig, VariantsConfig
from mi_decoder.data import Recording, check_recording, download, load_subject
from mi_decoder.evaluation import (
    CVResult,
    cross_validate_model,
    holm,
    make_outer_cv,
    paired_wilcoxon,
    summarize,
    wilcoxon_vs_chance,
)
from mi_decoder.models import make_lda_pipeline, make_mdm, make_ts_lr
from mi_decoder.pipeline import stack_sessions
from mi_decoder.preprocessing import filter_coefficients, preprocess
from mi_decoder.utils import get_logger, run_metadata, set_seeds, setup_logging, timer, write_json

log = get_logger("variants")

#: Robust standard deviation = 1.4826 × median absolute deviation (for normal data).
MAD_TO_SD = 1.4826


def outlier_trials(X: np.ndarray, n_mad: float) -> np.ndarray:
    """Mark trials whose amplitude lies far above that of the other trials.

    The amplitude of a trial is its largest peak-to-peak value over channels.
    On a log scale, a trial is an outlier if it lies more than ``n_mad`` robust
    standard deviations above the median. The rule adapts to each person and
    fold; a fixed threshold in µV does not, because typical amplitudes differ
    about fivefold between the two datasets.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, C, T)
        Band-passed epochs.
    n_mad : float
        Threshold in robust standard deviations.

    Returns
    -------
    ndarray of bool, shape (n_epochs,)
        ``True`` for trials to drop.
    """
    log_ptp = np.log(np.ptp(X, axis=2).max(axis=1))
    median = np.median(log_ptp)
    spread = MAD_TO_SD * np.median(np.abs(log_ptp - median))
    if spread == 0:
        return np.zeros(len(X), dtype=bool)
    return log_ptp > median + n_mad * spread


class RejectTrainingOutliers(MetaEstimatorMixin, BaseEstimator):
    """Fit an estimator without outlier trials, then predict for every trial.

    Rejection only touches the training fold. A BCI in use cannot skip a trial
    the user performed, and comparing variants needs the same test trials.

    Parameters
    ----------
    estimator : BaseEstimator
        Unfitted pipeline, e.g. CSP + LDA.
    n_mad : float
        Threshold of :func:`outlier_trials`.
    """

    def __init__(self, estimator: BaseEstimator, n_mad: float = 3.0):
        self.estimator = estimator
        self.n_mad = n_mad

    def fit(self, X: np.ndarray, y: np.ndarray) -> RejectTrainingOutliers:
        """Drop the outlier trials of this training set and fit a fresh estimator."""
        keep = ~outlier_trials(X, self.n_mad)
        self.n_rejected_ = int(np.sum(~keep))
        self.estimator_ = clone(self.estimator).fit(X[keep], y[keep])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict every trial, outliers included."""
        return self.estimator_.predict(X)

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Continuous score of the wrapped estimator (for ROC-AUC)."""
        return self.estimator_.decision_function(X)

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities of the wrapped estimator (for ROC-AUC)."""
        return self.estimator_.predict_proba(X)


def notch_filter(raw: mne.io.BaseRaw, line_freq: float) -> mne.io.BaseRaw:
    """Remove the mains frequency and its harmonics below Nyquist (zero-phase FIR, on a copy)."""
    freqs = np.arange(line_freq, raw.info["sfreq"] / 2, line_freq)
    return raw.copy().notch_filter(freqs, picks="eeg", method="fir", phase="zero", verbose="error")


def line_noise(raw: mne.io.BaseRaw, line_freq: float) -> tuple[float, np.ndarray, np.ndarray]:
    """How far the mains frequency stands out of the broadband spectrum.

    Returns
    -------
    peak_db : float
        Power at the mains frequency over the median power 2–5 Hz beside it, in dB.
    freqs : ndarray
        Frequencies of the spectrum (0.5 Hz steps).
    psd_db : ndarray
        Spectrum averaged over channels, in dB re 1 µV²/Hz.
    """
    eeg = raw.copy().pick("eeg").set_eeg_reference("average", projection=False, verbose="error")
    sfreq = eeg.info["sfreq"]
    spectrum = eeg.compute_psd(
        method="welch", fmin=1.0, fmax=sfreq / 2 - 1, n_fft=int(2 * sfreq), verbose="error"
    )
    freqs, psd = spectrum.freqs, spectrum.get_data().mean(axis=0)
    distance = np.abs(freqs - line_freq)
    peak = psd[np.argmin(distance)]
    beside = psd[(distance >= 2) & (distance <= 5)]
    return float(10 * np.log10(peak / np.median(beside))), freqs, 10 * np.log10(psd * 1e12)


def filter_gain_db(sfreq: float, pre, freq: float) -> float:
    """Gain of the band-pass FIR filter at one frequency, in dB."""
    _, response = signal.freqz(filter_coefficients(sfreq, pre), worN=[freq], fs=sfreq)
    return float(20 * np.log10(np.abs(response[0])))


def remove_eye_components(
    sessions: dict[str, mne.io.BaseRaw],
    dataset: DatasetConfig,
    var: VariantsConfig,
    seed: int,
) -> tuple[dict[str, mne.io.BaseRaw], int]:
    """Fit ICA on the continuous EEG and remove the components that follow the eyes.

    Steps: average reference (EOG channels stay) → a 1–40 Hz copy for fitting
    → ICA with ``ica_n_components`` components → components whose time course
    correlates with the eye channels above ``ica_threshold`` (z-score) are
    removed from the unfiltered, referenced recording. The band-pass of the
    main chain follows afterwards in :func:`mi_decoder.preprocessing.preprocess`.

    Parameters
    ----------
    sessions : dict of str to mne.io.BaseRaw
        The subject's recordings, one per session.
    dataset : DatasetConfig
        With ``evaluation == "session"`` ICA is fitted on the first (training)
        session only; otherwise on all of them.
    var : VariantsConfig
        ICA settings and eye channels.
    seed : int
        Random state of FastICA.

    Returns
    -------
    cleaned : dict of str to mne.io.BaseRaw
        The referenced recordings without the eye components.
    n_excluded : int
        Number of removed components.
    """
    referenced = {
        name: raw.copy().set_eeg_reference("average", projection=False, verbose="error")
        for name, raw in sessions.items()
    }
    names = list(referenced)
    fit_names = names[:1] if dataset.evaluation == "session" else names
    parts = [referenced[name].copy() for name in fit_names]
    fit_raw = parts[0] if len(parts) == 1 else mne.concatenate_raws(parts, verbose="error")
    picks = mne.pick_types(fit_raw.info, eeg=True, eog=True)
    fit_raw.filter(*var.ica_band, picks=picks, verbose="error")
    ica = mne.preprocessing.ICA(
        n_components=var.ica_n_components, method="fastica", rng=seed, max_iter="auto"
    )
    ica.fit(fit_raw, picks="eeg", verbose="error")
    eye, _ = ica.find_bads_eog(
        fit_raw,
        ch_name=list(var.eog_channels[dataset.name]),
        threshold=var.ica_threshold,
        verbose="error",
    )
    ica.exclude = list(eye)
    cleaned = {name: ica.apply(raw, verbose="error") for name, raw in referenced.items()}
    return cleaned, len(eye)


def regress_out_eog(
    sessions: dict[str, mne.io.BaseRaw], dataset: DatasetConfig, var: VariantsConfig
) -> dict[str, mne.io.BaseRaw]:
    """Subtract the eye channels from every EEG channel by least squares (Gratton et al. 1983).

    After the average reference, each EEG channel is modelled as
    x_c(t) = brain_c(t) + Σ_k b_ck · eog_k(t); the weights b are fitted on the
    first (training) session with ``mne.preprocessing.EOGRegression`` and the
    fitted EOG part is removed from all sessions. The fit uses a 1–40 Hz copy
    (as ICA does), so slow drifts do not dominate the weights.
    """
    referenced = {
        name: raw.copy().set_eeg_reference("average", projection=False, verbose="error")
        for name, raw in sessions.items()
    }
    eog = list(var.eog_channels[dataset.name])
    first = next(iter(referenced.values()))
    fit_raw = first.copy().filter(
        *var.ica_band, picks=mne.pick_types(first.info, eeg=True, eog=True), verbose="error"
    )
    model = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact=eog).fit(fit_raw)
    return {name: model.apply(raw) for name, raw in referenced.items()}


def variant_epochs(
    recording: Recording, dataset: DatasetConfig, cfg: Config, variant: str
) -> tuple[dict[str, mne.Epochs], int | None]:
    """Epochs of one subject after the pre-processing of one variant.

    Returns
    -------
    epochs : dict of str to mne.Epochs
        One ``Epochs`` per session, cut in the display window.
    n_ica_excluded : int | None
        Removed ICA components (``ica_eog`` only).
    """
    var = cfg.variants
    pre = cfg.preprocessing
    sessions = recording.sessions
    n_excluded = None
    if variant in var.bands:
        l_freq, h_freq = var.bands[variant]
        pre = replace(pre, l_freq=l_freq, h_freq=h_freq)
    elif variant == "notch":
        line = var.line_freq[dataset.name]
        sessions = {name: notch_filter(raw, line) for name, raw in sessions.items()}
    elif variant == "ica_eog":
        sessions, n_excluded = remove_eye_components(sessions, dataset, var, cfg.seed)
    elif variant == "eog_regression":
        sessions = regress_out_eog(sessions, dataset, var)
    elif variant not in ("default", "reject_train"):
        raise ValueError(f"Unknown variant {variant!r}")
    epochs = {name: preprocess(raw, pre, dataset.event_map) for name, raw in sessions.items()}
    return epochs, n_excluded


def build_variant_model(name: str, cfg: Config, rank: int) -> BaseEstimator:
    """CSP + LDA as in the main run, or one of the two Riemannian pipelines."""
    var = cfg.variants
    if name == "csp_lda":
        return make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg, rank)
    if name == "mdm":
        return make_mdm(var.covariance)
    if name == "ts_lr":
        return make_ts_lr(var.covariance, var.ts_lr_C)
    raise ValueError(f"Unknown model {name!r}")


@dataclass
class VariantOutcome:
    """All variants and models of one subject (or the reason it was excluded)."""

    subject: int
    excluded: str | None = None
    results: dict[tuple[str, str], CVResult] = field(default_factory=dict)
    n_trials: int = 0
    rejected: list[int] = field(default_factory=list)
    n_train: list[int] = field(default_factory=list)
    ica_excluded: int | None = None
    line_noise_db: float | None = None
    psd: tuple[np.ndarray, np.ndarray] | None = None
    fit_seconds: dict[str, float] = field(default_factory=dict)


def process_subject_variants(cfg: Config, dataset_name: str, subject: int) -> VariantOutcome:
    """Evaluate every variant and model for one subject on the main run's folds.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    subject : int
        Subject ID.

    Returns
    -------
    VariantOutcome
        Results keyed by ``(variant, model)``, or ``excluded`` with the reason.
    """
    setup_logging()  # worker processes start without handlers
    mne.set_log_level("WARNING")
    set_seeds(cfg.seed)
    dataset = cfg.dataset(dataset_name)
    var = cfg.variants
    try:
        recording = load_subject(dataset, subject)
    except Exception as exc:  # noqa: BLE001 - every failure is reported, none hidden
        return VariantOutcome(subject, excluded=f"loading failed: {exc}")
    problems = check_recording(recording, dataset)
    if problems:
        return VariantOutcome(subject, excluded="; ".join(problems))

    outcome = VariantOutcome(subject)
    first = next(iter(recording.sessions.values()))
    peak_db, freqs, psd_db = line_noise(first, var.line_freq[dataset_name])
    outcome.line_noise_db, outcome.psd = peak_db, (freqs, psd_db)

    default: tuple[np.ndarray, np.ndarray, Any] | None = None
    for variant in var.names(dataset_name):
        n_excluded = None
        if variant == "reject_train":
            X, y, cv = default
        else:
            epochs, n_excluded = variant_epochs(recording, dataset, cfg, variant)
            if n_excluded is not None:
                outcome.ica_excluded = n_excluded
            X, y, sessions = stack_sessions(epochs, dataset.classification_window)
            cv = make_outer_cv(dataset, cfg.evaluation, sessions)
        if default is None:
            if min(np.sum(y == 0), np.sum(y == 1)) < dataset.min_trials_per_class:
                return VariantOutcome(subject, excluded="too few trials after epoching")
            default = (X, y, cv)
        elif not np.array_equal(y, default[1]):
            raise RuntimeError(f"S{subject:03d} {variant}: trials differ from the default variant")
        # The average reference removes one dimension, every removed ICA component one more.
        rank = X.shape[1] - 1 - (n_excluded or 0)
        for model in var.models:
            estimator = build_variant_model(model, cfg, rank=rank)
            if variant == "reject_train":
                estimator = RejectTrainingOutliers(estimator, var.reject_mad)
            set_seeds(cfg.seed)  # same start for every model, independent of model order
            with timer() as took:
                outcome.results[(variant, model)] = cross_validate_model(estimator, X, y, cv)
            outcome.fit_seconds[model] = outcome.fit_seconds.get(model, 0.0) + took["seconds"]
        if variant == "reject_train":
            folds = list(cv.split(X, y))
            outcome.rejected = [
                int(outlier_trials(X[train], var.reject_mad).sum()) for train, _ in folds
            ]
            outcome.n_train = [len(train) for train, _ in folds]
    outcome.n_trials = len(default[1])
    log.info(
        "%s S%03d: %s",
        dataset_name,
        subject,
        ", ".join(
            f"{m} {outcome.results[('default', m)].metrics['accuracy']:.3f}" for m in var.models
        ),
    )
    return outcome


def per_subject_table(outcomes: list[VariantOutcome]) -> pd.DataFrame:
    """One row per subject, variant and model with the four metrics."""
    rows = [
        {"subject": o.subject, "variant": variant, "model": model, **result.metrics}
        for o in outcomes
        for (variant, model), result in o.results.items()
    ]
    return pd.DataFrame(rows)


def subject_info_table(outcomes: list[VariantOutcome]) -> pd.DataFrame:
    """Per subject: trials, line noise, removed ICA components, rejected training trials."""
    return pd.DataFrame(
        [
            {
                "subject": o.subject,
                "n_trials": o.n_trials,
                "line_noise_db": o.line_noise_db,
                "ica_excluded": o.ica_excluded,
                "rejected_mean": float(np.mean(o.rejected)),
                "rejected_share": float(np.sum(o.rejected) / np.sum(o.n_train)),
            }
            for o in outcomes
        ]
    )


def comparison_rows(per_subject: pd.DataFrame, variants: list[str], models: list[str]):
    """Paired Wilcoxon tests in two families, each with Holm-adjusted p-values.

    * ``variant_vs_default``: every variant against ``default``, per model.
    * ``model_vs_csp_lda``: every Riemannian model against CSP + LDA, per variant.
    """
    wide = per_subject.pivot_table(index="subject", columns=["variant", "model"], values="accuracy")
    rows = []
    for model in models:
        for variant in variants[1:]:
            test = paired_wilcoxon(
                wide[(variant, model)].to_numpy(), wide[("default", model)].to_numpy()
            )
            rows.append(
                {
                    "family": "variant_vs_default",
                    "a": variant,
                    "b": "default",
                    "variant": variant,
                    "model": model,
                    **test,
                }
            )
    for variant in variants:
        for model in models:
            if model == "csp_lda":
                continue
            test = paired_wilcoxon(
                wide[(variant, model)].to_numpy(), wide[(variant, "csp_lda")].to_numpy()
            )
            rows.append(
                {
                    "family": "model_vs_csp_lda",
                    "a": model,
                    "b": "csp_lda",
                    "variant": variant,
                    "model": model,
                    **test,
                }
            )
    table = pd.DataFrame(rows)
    table["pvalue_holm"] = np.nan
    for _, index in table.groupby("family").groups.items():
        table.loc[index, "pvalue_holm"] = holm(table.loc[index, "pvalue"].to_numpy())
    return table


def reproduction_check(per_subject: pd.DataFrame, main_file: Path) -> dict[str, Any]:
    """Compare CSP + LDA in the ``default`` variant with the main run, subject by subject."""
    if not main_file.is_file():
        return {"main_run": str(main_file), "available": False}
    main = pd.read_csv(main_file).query("model == 'csp_lda'").set_index("subject")["accuracy"]
    ours = per_subject.query("variant == 'default' and model == 'csp_lda'").set_index("subject")
    common = ours.index.intersection(main.index)
    difference = np.abs(ours.loc[common, "accuracy"].to_numpy() - main.loc[common].to_numpy())
    return {
        "main_run": main_file.parent.name,
        "available": True,
        "n_subjects_compared": int(len(common)),
        "max_abs_difference": float(difference.max()) if len(common) else None,
        "identical": bool(len(common) == len(ours) and difference.max() < 5e-4),
    }


def run_variants(
    cfg: Config,
    dataset_name: str,
    mode: str,
    *,
    n_jobs: int | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all variants and models and write ``results/<dataset>/variants-<mode>/``.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    mode : {"quick", "full"}
        Subject selection, as in ``run``.
    n_jobs : int | None
        Parallel subjects; ``None`` follows ``cfg.n_jobs``.
    output_dir : Path | None
        Defaults to ``results/<dataset>/variants-<mode>``.

    Returns
    -------
    dict
        The content of ``summary.json``.
    """
    dataset = cfg.dataset(dataset_name)
    var = cfg.variants
    n_jobs = cfg.n_jobs if n_jobs is None else n_jobs
    out = output_dir or cfg.results_dir / dataset_name / f"variants-{mode}"
    subjects = dataset.subjects(mode)
    variants, models = var.names(dataset_name), list(var.models)
    summary: dict[str, Any] = {
        "metadata": run_metadata(dataset=dataset_name, mode=mode, seed=cfg.seed, n_jobs=n_jobs)
    }
    summary["metadata"].update(settings=asdict(var), variants=variants, models=models)

    with timer() as total_time:
        download(dataset, subjects)
        outcomes = Parallel(n_jobs=n_jobs)(
            delayed(process_subject_variants)(cfg, dataset_name, s) for s in subjects
        )
        valid = [o for o in outcomes if o.excluded is None]
        excluded = [{"subject": o.subject, "reason": o.excluded} for o in outcomes if o.excluded]
        for item in excluded:
            log.warning("Excluded subject %d: %s", item["subject"], item["reason"])
        if not valid:
            raise RuntimeError("No valid subject left")

        per_subject = per_subject_table(valid)
        info = subject_info_table(valid)
        comparisons = comparison_rows(per_subject, variants, models)
        out.mkdir(parents=True, exist_ok=True)
        per_subject.to_csv(out / "metrics_per_subject.csv", index=False, float_format="%.4f")
        info.to_csv(out / "subject_info.csv", index=False, float_format="%.3f")
        comparisons.to_csv(out / "comparisons.csv", index=False, float_format="%.4f")

        line = var.line_freq[dataset_name]
        sfreq = dataset.expected_sfreq
        gains = {"default": filter_gain_db(sfreq, cfg.preprocessing, line)}
        for name, (l_freq, h_freq) in var.bands.items():
            band = replace(cfg.preprocessing, l_freq=l_freq, h_freq=h_freq)
            gains[name] = filter_gain_db(sfreq, band, line)
        summary.update(
            n_subjects=len(valid),
            subjects=[o.subject for o in valid],
            excluded_subjects=excluded,
            metrics={
                variant: summarize(group)
                for variant, group in per_subject.groupby("variant", sort=False)
            },
            group_vs_chance={
                variant: {
                    model: wilcoxon_vs_chance(g["accuracy"].to_numpy())
                    for model, g in group.groupby("model", sort=False)
                }
                for variant, group in per_subject.groupby("variant", sort=False)
            },
            comparisons=comparisons.to_dict(orient="records"),
            reproduces_main_run=reproduction_check(
                per_subject, cfg.results_dir / dataset_name / mode / "metrics_per_subject.csv"
            ),
            line_noise={
                "line_freq": line,
                "peak_db": {
                    "median": float(info["line_noise_db"].median()),
                    "min": float(info["line_noise_db"].min()),
                    "max": float(info["line_noise_db"].max()),
                    "n_over_10db": int((info["line_noise_db"] > 10).sum()),
                },
                "filter_gain_db": gains,
            },
            ica={
                "median_excluded": float(info["ica_excluded"].median()),
                "max_excluded": int(info["ica_excluded"].max()),
                "n_subjects_none": int((info["ica_excluded"] == 0).sum()),
            },
            rejection={
                "median_share": float(info["rejected_share"].median()),
                "max_share": float(info["rejected_share"].max()),
                "n_subjects_none": int((info["rejected_mean"] == 0).sum()),
            },
            seconds_per_subject={
                model: float(np.median([o.fit_seconds[model] for o in valid])) for model in models
            },
        )

        fig_dir = out / "figures"
        plots.plot_variant_differences(per_subject, variants, models, fig_dir / "variants.png")
        plots.plot_riemann_vs_csp(per_subject, models, fig_dir / "riemann_vs_csp.png")
        freqs = valid[0].psd[0]
        plots.plot_line_noise(
            freqs,
            np.mean([o.psd[1] for o in valid], axis=0),
            info["line_noise_db"].to_numpy(),
            line,
            (cfg.preprocessing.l_freq, cfg.preprocessing.h_freq),
            fig_dir / "line_noise.png",
        )

    summary["runtime_seconds"] = {"total": total_time["seconds"]}
    write_json(out / "summary.json", summary)
    log.info("Results written to %s", out)
    return summary
