"""Run the whole analysis for one dataset.

load → check → pre-process → evaluate every model on the same folds →
permutation test → decoding over time → spectra → save tables → draw figures.

:func:`process_subject` handles one subject and runs in parallel worker
processes; :func:`run_dataset` collects the subjects and writes all results to
``results/<dataset>/<mode>/``.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator

from mi_decoder import plots
from mi_decoder.config import Config
from mi_decoder.data import check_recording, download, load_subject
from mi_decoder.evaluation import (
    CVResult,
    PermutationResult,
    binomial_chance_threshold,
    cross_validate_model,
    make_outer_cv,
    paired_wilcoxon,
    permutation_test,
    sliding_window_accuracy,
    summarize,
    wilcoxon_vs_chance,
)
from mi_decoder.features import make_csp
from mi_decoder.models import build_classical_models, make_eegnet, make_lda_pipeline
from mi_decoder.preprocessing import (
    TrialCounts,
    bandpass_filter,
    epoch_counts,
    epochs_to_arrays,
    filter_coefficients,
    filter_summary,
    preprocess,
    set_average_reference,
)
from mi_decoder.reference import run_reference_check
from mi_decoder.utils import (
    get_logger,
    run_metadata,
    set_seeds,
    setup_logging,
    timer,
    write_json,
)

log = get_logger("pipeline")

#: Channels over the left (C3) and right (C4) hand area of the motor cortex.
MOTOR_CHANNELS = ("C3", "C4")
#: Part of the trial used for the spectra (imagery is under way, cue response is over).
SPECTRUM_WINDOW = (0.5, 3.5)
#: Frequencies of the time-frequency maps and the baseline before the cue.
TFR_FREQS = np.arange(6.0, 36.0, 1.0)
TFR_BASELINE = (-0.75, -0.25)


@dataclass
class SubjectOutcome:
    """Everything computed for one subject (or the reason it was excluded)."""

    subject: int
    excluded: str | None = None
    counts: TrialCounts | None = None
    results: dict[str, CVResult] = field(default_factory=dict)
    permutation: PermutationResult | None = None
    sliding: tuple[np.ndarray, np.ndarray] | None = None
    spectra: dict[str, Any] = field(default_factory=dict)


def build_models(
    cfg: Config, X: np.ndarray, sfreq: float, *, eegnet: bool
) -> dict[str, BaseEstimator]:
    """All models of this run; every model gets the same epochs and folds."""
    rank = X.shape[1] - 1  # the average reference removes exactly one dimension
    built = build_classical_models(cfg.csp, cfg.svm, cfg.evaluation.random_state, rank)
    if eegnet:
        torch.set_num_threads(1)  # one thread per worker: faster in parallel, reproducible
        built["eegnet"] = make_eegnet(
            X.shape[1], X.shape[2], sfreq, cfg.eegnet, cfg.evaluation.random_state
        )
    return built


def stack_sessions(
    epochs_by_session: dict[str, mne.Epochs], window: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate the sessions' arrays and remember the session of every trial."""
    X_parts, y_parts, session_parts = [], [], []
    for index, epochs in enumerate(epochs_by_session.values()):
        X, y = epochs_to_arrays(epochs, window)
        X_parts.append(X)
        y_parts.append(y)
        session_parts.append(np.full(len(y), index))
    return np.concatenate(X_parts), np.concatenate(y_parts), np.concatenate(session_parts)


def _spectra(raw_by_session: dict[str, mne.io.BaseRaw], cfg: Config, event_map: dict[str, str]):
    """Class-wise spectra and ERD/ERS maps at C3/C4 from broadband epochs."""
    epochs = mne.concatenate_epochs(
        [
            preprocess(raw, cfg.preprocessing, event_map, bandpass=False)
            for raw in raw_by_session.values()
        ],
        verbose="error",
    ).pick(list(MOTOR_CHANNELS))
    sfreq = epochs.info["sfreq"]
    out: dict[str, Any] = {"psd": {}, "tfr": {}}
    for label in ("left", "right"):
        spectrum = epochs[label].compute_psd(
            method="welch",
            fmin=4.0,
            fmax=40.0,
            tmin=SPECTRUM_WINDOW[0],
            tmax=SPECTRUM_WINDOW[1],
            n_fft=int(sfreq),
            verbose="error",
        )
        out["psd_freqs"] = spectrum.freqs
        out["psd"][label] = 10 * np.log10(spectrum.get_data().mean(axis=0) * 1e12)
        tfr = epochs[label].compute_tfr(
            "morlet",
            freqs=TFR_FREQS,
            n_cycles=TFR_FREQS / 2,
            decim=4,
            average=True,
            return_itc=False,
            verbose="error",
        )
        tfr.apply_baseline(TFR_BASELINE, mode="percent", verbose="error")
        tfr.crop(tmin=-0.5, tmax=3.5)
        out["tfr_times"], out["tfr_freqs"] = tfr.times, tfr.freqs
        out["tfr"][label] = tfr.data * 100  # fraction → percent
    return out


def process_subject(
    cfg: Config, dataset_name: str, subject: int, mode: str, eegnet: bool
) -> SubjectOutcome:
    """Load, check, pre-process and evaluate one subject.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    subject : int
        Subject ID.
    mode : {"quick", "full"}
        Decides the number of permutations.
    eegnet : bool
        Also train EEGNet.

    Returns
    -------
    SubjectOutcome
        Results, or ``excluded`` with the reason.
    """
    setup_logging()  # worker processes start without handlers
    mne.set_log_level("WARNING")
    set_seeds(cfg.seed)
    dataset = cfg.dataset(dataset_name)
    try:
        recording = load_subject(dataset, subject)
    except Exception as exc:  # noqa: BLE001 - every failure is reported, none hidden
        return SubjectOutcome(subject, excluded=f"loading failed: {exc}")
    problems = check_recording(recording, dataset)
    if problems:
        return SubjectOutcome(subject, excluded="; ".join(problems))

    epochs = {
        name: preprocess(raw, cfg.preprocessing, dataset.event_map)
        for name, raw in recording.sessions.items()
    }
    counts = [epoch_counts(e) for e in epochs.values()]
    total = TrialCounts(*(sum(getattr(c, f) for c in counts) for f in ("left", "right", "dropped")))
    if min(total.left, total.right) < dataset.min_trials_per_class:
        return SubjectOutcome(
            subject, excluded=f"too few trials after epoching: {total}", counts=total
        )

    X, y, sessions = stack_sessions(epochs, dataset.classification_window)
    cv = make_outer_cv(dataset, cfg.evaluation, sessions)
    outcome = SubjectOutcome(subject, counts=total)
    sfreq = next(iter(epochs.values())).info["sfreq"]
    for name, estimator in build_models(cfg, X, sfreq, eegnet=eegnet).items():
        set_seeds(cfg.seed)  # same start for every model, independent of model order
        outcome.results[name] = cross_validate_model(estimator, X, y, cv)

    baseline = make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg, rank=X.shape[1] - 1)
    outcome.permutation = permutation_test(
        baseline,
        X,
        y,
        cv,
        cfg.evaluation.n_permutations(mode),
        cfg.evaluation.random_state,
    )
    X_full, _, _ = stack_sessions(epochs, cfg.preprocessing.display_window)
    times = next(iter(epochs.values())).times
    outcome.sliding = sliding_window_accuracy(
        baseline,
        X_full,
        y,
        times,
        cv,
        cfg.evaluation.sliding_window,
        cfg.evaluation.sliding_step,
    )
    outcome.spectra = _spectra(recording.sessions, cfg, dataset.event_map)
    log.info(
        "%s S%03d: %s",
        dataset_name,
        subject,
        ", ".join(f"{m} {r.metrics['accuracy']:.3f}" for m, r in outcome.results.items()),
    )
    return outcome


def _per_subject_table(outcomes: list[SubjectOutcome]) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        for model, result in outcome.results.items():
            row = {"subject": outcome.subject, "model": model, **result.metrics}
            row.update(
                n_left=outcome.counts.left,
                n_right=outcome.counts.right,
                n_dropped=outcome.counts.dropped,
                perm_pvalue=outcome.permutation.pvalue if model == "csp_lda" else np.nan,
                best_params=_most_common_params(result),
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _most_common_params(result: CVResult) -> str:
    choices = [str(d["best_params"]) for d in result.details if "best_params" in d]
    return Counter(choices).most_common(1)[0][0] if choices else ""


def _hyperparameter_table(outcomes: list[SubjectOutcome]) -> pd.DataFrame:
    rows = [
        {"subject": o.subject, "model": model, "fold": fold, **details["best_params"]}
        for o in outcomes
        for model, result in o.results.items()
        for fold, details in enumerate(result.details)
        if "best_params" in details
    ]
    return pd.DataFrame(rows)


def comparison_table(per_subject: pd.DataFrame) -> pd.DataFrame:
    """Paired Wilcoxon test for every pair of models over the same subjects."""
    wide = per_subject.pivot(index="subject", columns="model", values="accuracy")
    rows = [
        {"model_a": a, "model_b": b, **paired_wilcoxon(wide[a].to_numpy(), wide[b].to_numpy())}
        for a, b in itertools.combinations(wide.columns, 2)
    ]
    return pd.DataFrame(rows)


def _group_mean(outcomes: list[SubjectOutcome], key: str) -> dict[str, np.ndarray]:
    return {
        label: np.mean([o.spectra[key][label] for o in outcomes], axis=0)
        for label in ("left", "right")
    }


def _example_subject_figures(
    cfg: Config, dataset_name: str, subject: int, accuracy: float, fig_dir: Path
):
    """Filter response, spectra before/after filtering and CSP patterns of one subject."""
    dataset = cfg.dataset(dataset_name)
    raw = next(iter(load_subject(dataset, subject).sessions.values()))
    referenced = set_average_reference(raw.copy())
    filtered = bandpass_filter(referenced.copy(), cfg.preprocessing)
    pre = cfg.preprocessing
    sfreq = raw.info["sfreq"]
    plots.plot_filter_response(
        filter_coefficients(sfreq, pre),
        sfreq,
        pre.l_freq,
        pre.h_freq,
        fig_dir / "filter_response.png",
    )
    plots.plot_psd_before_after(
        referenced, filtered, pre.l_freq, pre.h_freq, fig_dir / "psd_before_after_filter.png"
    )

    epochs = preprocess(raw, pre, dataset.event_map)
    X, y = epochs_to_arrays(epochs, dataset.classification_window)
    csp = make_csp(cfg.csp.n_components, cfg.csp.reg)
    with mne.utils.use_log_level("warning"):
        csp.fit(X, y)
    plots.plot_csp_patterns(csp, epochs.info, subject, accuracy, fig_dir / "csp_patterns.png")


def run_dataset(
    cfg: Config,
    dataset_name: str,
    mode: str,
    *,
    eegnet: bool | None = None,
    n_jobs: int | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all subjects of a dataset and write tables, summary and figures.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    mode : {"quick", "full"}
        Subject selection and number of permutations.
    eegnet : bool | None
        Train EEGNet too; ``None`` follows ``cfg.eegnet.enabled``.
    n_jobs : int | None
        Parallel subjects; ``None`` follows ``cfg.n_jobs``.
    output_dir : Path | None
        Defaults to ``results/<dataset>/<mode>``.

    Returns
    -------
    dict
        The content of ``summary.json``.
    """
    dataset = cfg.dataset(dataset_name)
    eegnet = cfg.eegnet.enabled if eegnet is None else eegnet
    n_jobs = cfg.n_jobs if n_jobs is None else n_jobs
    out = output_dir or cfg.results_dir / dataset_name / mode
    fig_dir = out / "figures"
    subjects = dataset.subjects(mode)
    summary: dict[str, Any] = {
        "metadata": run_metadata(dataset=dataset_name, mode=mode, seed=cfg.seed, n_jobs=n_jobs)
    }
    summary["metadata"]["eegnet"] = eegnet

    with timer() as total_time:
        if dataset_name == "physionet":
            reference = run_reference_check(cfg.reference)
            write_json(out / "reference_check.json", reference.to_dict())
            summary["reference_check"] = reference.to_dict()
            if not reference.passed:
                raise RuntimeError(f"Gate 1 failed: {reference.to_dict()}")

        download(dataset, subjects)
        with timer() as subject_time:
            outcomes = Parallel(n_jobs=n_jobs)(
                delayed(process_subject)(cfg, dataset_name, s, mode, eegnet) for s in subjects
            )
        valid = [o for o in outcomes if o.excluded is None]
        excluded = [{"subject": o.subject, "reason": o.excluded} for o in outcomes if o.excluded]
        for item in excluded:
            log.warning("Excluded subject %d: %s", item["subject"], item["reason"])
        if not valid:
            raise RuntimeError("No valid subject left")

        per_subject = _per_subject_table(valid)
        comparison = comparison_table(per_subject)
        out.mkdir(parents=True, exist_ok=True)
        per_subject.to_csv(out / "metrics_per_subject.csv", index=False, float_format="%.4f")
        comparison.to_csv(out / "model_comparison.csv", index=False, float_format="%.4f")
        _hyperparameter_table(valid).to_csv(out / "hyperparameters.csv", index=False)
        pd.DataFrame(excluded, columns=["subject", "reason"]).to_csv(
            out / "excluded_subjects.csv", index=False
        )
        sliding = pd.DataFrame(
            [
                {"subject": o.subject, "center": round(float(c), 3), "accuracy": a}
                for o in valid
                for c, a in zip(*o.sliding, strict=True)
            ]
        )
        sliding.to_csv(out / "time_resolved_accuracy.csv", index=False, float_format="%.4f")

        n_trials = int(np.median([o.counts.left + o.counts.right for o in valid]))
        if dataset.evaluation == "session":
            n_trials //= 2  # only the second session is tested
        alpha = cfg.evaluation.alpha
        threshold = binomial_chance_threshold(n_trials, alpha)
        pvalues = per_subject.loc[per_subject["model"] == "csp_lda", "perm_pvalue"]
        summary.update(
            n_subjects=len(valid),
            subjects=[o.subject for o in valid],
            excluded_subjects=excluded,
            trials={
                "median_per_subject": n_trials,
                "total_dropped": int(sum(o.counts.dropped for o in valid)),
            },
            filter=filter_summary(dataset.expected_sfreq, cfg.preprocessing),
            metrics=summarize(per_subject),
            group_vs_chance={
                model: wilcoxon_vs_chance(group["accuracy"].to_numpy())
                for model, group in per_subject.groupby("model", sort=False)
            },
            permutation={
                "model": "csp_lda",
                "n_permutations": cfg.evaluation.n_permutations(mode),
                "alpha": alpha,
                "n_significant": int((pvalues < alpha).sum()),
                "fraction_significant": float((pvalues < alpha).mean()),
            },
            binomial_threshold={"n_trials": n_trials, "alpha": alpha, "accuracy": threshold},
            model_comparison=comparison.to_dict(orient="records"),
            confusion={
                model: np.sum([o.results[model].confusion for o in valid], axis=0).tolist()
                for model in per_subject["model"].unique()
            },
        )

        # figures
        main_model = "csp_svm"
        plots.plot_subject_accuracies(
            per_subject, main_model, threshold, alpha, fig_dir / "subject_accuracy.png"
        )
        plots.plot_confusion(
            np.array(summary["confusion"][main_model]), main_model, fig_dir / "confusion_matrix.png"
        )
        plots.plot_model_comparison(per_subject, comparison, fig_dir / "model_comparison.png")
        plots.plot_time_resolved(
            sliding, dataset.classification_window, fig_dir / "time_resolved_accuracy.png"
        )
        plots.plot_psd_c3_c4(
            valid[0].spectra["psd_freqs"],
            _group_mean(valid, "psd"),
            len(valid),
            fig_dir / "psd_c3_c4.png",
        )
        plots.plot_erd_maps(
            valid[0].spectra["tfr_times"],
            valid[0].spectra["tfr_freqs"],
            _group_mean(valid, "tfr"),
            fig_dir / "erd_ers_c3_c4.png",
        )
        lda = per_subject[per_subject["model"] == "csp_lda"].set_index("subject")["accuracy"]
        best = int(lda.idxmax())
        _example_subject_figures(cfg, dataset_name, best, float(lda[best]), fig_dir)
        histories = [
            d["history"]
            for o in valid
            if "eegnet" in o.results
            for d in o.results["eegnet"].details
            if "history" in d
        ]
        if histories:
            plots.plot_learning_curves(histories, fig_dir / "eegnet_learning_curves.png")
            best_epochs = [int(np.argmin(h["valid_loss"])) + 1 for h in histories]
            summary["eegnet_training"] = {
                "n_fits": len(histories),
                "best_epoch_median": float(np.median(best_epochs)),
                "epochs_run_median": float(np.median([len(h["valid_loss"]) for h in histories])),
            }

    summary["runtime_seconds"] = {
        "subjects": subject_time["seconds"],
        "total": total_time["seconds"],
    }
    write_json(out / "summary.json", summary)
    log.info("Results written to %s", out)
    return summary
