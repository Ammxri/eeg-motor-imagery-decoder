"""Leave-one-subject-out (LOSO) evaluation.

Within-subject decoding (:func:`mi_decoder.pipeline.run_dataset`) trains and
tests on the same person. LOSO asks the harder and more practical question:
how well does a decoder that was trained on *other* people work for a new user
who has not recorded a single calibration trial?

For every subject s: fit each model on the trials of all other subjects, then
test it on all trials of s. Nothing about s, not even its unlabelled data,
enters training. The one exception is the Euclidean-alignment variant
(``ea_csp_lda``), which re-centres every subject on its own mean covariance.
That uses the new user's unlabelled EEG (no labels), as a real system could do
with a short resting recording; it is reported separately for that reason.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from mi_decoder import plots
from mi_decoder.config import Config
from mi_decoder.data import check_recording, download, load_subject
from mi_decoder.evaluation import (
    _fold_details,
    binomial_chance_threshold,
    compute_metrics,
    decision_scores,
    paired_wilcoxon,
    summarize,
    wilcoxon_vs_chance,
)
from mi_decoder.models import make_eegnet, make_lda_pipeline, make_svm_pipeline, svm_param_grid
from mi_decoder.pipeline import comparison_table, stack_sessions
from mi_decoder.preprocessing import preprocess
from mi_decoder.utils import (
    get_logger,
    run_metadata,
    set_seeds,
    setup_logging,
    timer,
    write_json,
)

log = get_logger("cross_subject")


@dataclass
class SubjectEpochs:
    """Classification-window epochs of one subject, or why it was excluded."""

    subject: int
    X: np.ndarray | None = None
    y: np.ndarray | None = None
    sfreq: float | None = None
    excluded: str | None = None


def load_subject_epochs(
    cfg: Config, dataset_name: str, subject: int, protocol: dict[str, Any] | None = None
) -> SubjectEpochs:
    """Load, check and pre-process one subject; all (or the chosen) sessions are pooled.

    Parameters
    ----------
    cfg : Config
        Full configuration (pre-processing as in the within-subject analysis).
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    subject : int
        Subject ID.
    protocol : dict | None
        A literature protocol from ``cross_subject.protocols``: its window,
        band-pass switch and sessions replace the defaults. Without band-pass
        only the mean of every epoch and channel is removed.

    Returns
    -------
    SubjectEpochs
        ``X`` with shape ``(n_epochs, C, T)`` as float32 and labels ``y``.
    """
    setup_logging()
    mne.set_log_level("WARNING")
    dataset = cfg.dataset(dataset_name)
    window = tuple(protocol["window"]) if protocol else dataset.classification_window
    bandpass = protocol["bandpass"] if protocol else True
    sessions = protocol["sessions"] if protocol else None
    try:
        recording = load_subject(dataset, subject)
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        return SubjectEpochs(subject, excluded=f"loading failed: {exc}")
    problems = check_recording(recording, dataset)
    if problems:
        return SubjectEpochs(subject, excluded="; ".join(problems))
    epochs = {
        name: preprocess(raw, cfg.preprocessing, dataset.event_map, bandpass=bandpass)
        for name, raw in recording.sessions.items()
        if sessions is None or name in sessions
    }
    X, y, _ = stack_sessions(epochs, window)
    if not bandpass:
        X = X - X.mean(axis=2, keepdims=True)  # remove the DC offset of every epoch
    if min(np.sum(y == 0), np.sum(y == 1)) < dataset.min_trials_per_class:
        return SubjectEpochs(subject, excluded="too few trials after epoching")
    sfreq = next(iter(epochs.values())).info["sfreq"]
    return SubjectEpochs(subject, X.astype(np.float32), y, sfreq)


def euclidean_alignment(X: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Re-centre all trials of ONE subject on that subject's mean covariance.

    R = 1/n Σ_i X_i X_iᵀ / T and X̃_i = R^(−1/2) X_i (He & Wu 2020). Afterwards
    the mean covariance of every subject is the identity (on the subspace with
    variance), so differences in head size, impedance or overall power between
    people shrink. No labels are used. After the average reference R has rank
    C − 1; the inverse square root is taken on the directions with variance.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, C, T)
        All trials of one subject.
    tol : float
        Relative threshold below which a direction counts as empty.

    Returns
    -------
    ndarray, shape (n_epochs, C, T)
        Aligned trials (float32).
    """
    covs = np.einsum("nct,ndt->ncd", X, X, dtype=np.float64) / X.shape[2]
    variances, directions = np.linalg.eigh(covs.mean(axis=0))
    keep = variances > tol * variances.max()
    inverse_sqrt = (directions[:, keep] / np.sqrt(variances[keep])) @ directions[:, keep].T
    return np.einsum("cd,ndt->nct", inverse_sqrt, X).astype(np.float32)


#: Models trained per held-out subject (cheap); EEGNet is trained per group fold.
CLASSICAL_MODELS = ("csp_lda", "csp_svm", "ea_csp_lda")


def build_loso_models(
    cfg: Config, n_chans: int, n_times: int, sfreq: float, names: Sequence[str]
) -> dict[str, BaseEstimator]:
    """Unfitted models of a LOSO run, keyed by report name.

    The SVM chooses its CSP and SVM settings with an inner ``GroupKFold`` over
    the *training subjects*, so the inner validation also measures transfer to
    people the model has not seen.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    n_chans, n_times, sfreq : int, int, float
        Shape and sampling rate of one epoch.
    names : sequence of str
        Models to build: ``csp_lda``, ``csp_svm``, ``ea_csp_lda``, ``eegnet``.
    """
    rank = n_chans - 1  # average reference
    factories = {
        "csp_lda": lambda: make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg, rank),
        "csp_svm": lambda: GridSearchCV(
            make_svm_pipeline(rank=rank),
            svm_param_grid(cfg.csp, cfg.svm),
            cv=GroupKFold(cfg.cross_subject.inner_folds),
            scoring="accuracy",
            refit=True,
            n_jobs=1,
            error_score="raise",
        ),
        "ea_csp_lda": lambda: make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg, rank),
        "eegnet": lambda: make_eegnet(
            n_chans, n_times, sfreq, cfg.eegnet, cfg.evaluation.random_state
        ),
    }
    return {name: factories[name]() for name in names}


def _fit_and_test(
    model: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[BaseEstimator, np.ndarray, np.ndarray]:
    """Fit on the training subjects; return the model, predictions and scores."""
    with mne.utils.use_log_level("warning"):
        if isinstance(model, GridSearchCV):
            model.fit(X_train, y_train, groups=groups_train)
        else:
            model.fit(X_train, y_train)
        return model, model.predict(X_test), decision_scores(model, X_test)


def _result(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray, details: dict) -> dict:
    return {
        "metrics": compute_metrics(y_true, y_pred, scores),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "details": details,
    }


def evaluate_held_out_subject(
    cfg: Config,
    held_out: int,
    X: np.ndarray,
    X_aligned: np.ndarray | None,
    y: np.ndarray,
    groups: np.ndarray,
    sfreq: float,
    names: Sequence[str],
) -> dict[str, Any]:
    """Train the classical models on all other subjects and test them on ``held_out``.

    Returns
    -------
    dict
        ``{"subject", "n_trials", "results": {model: {"metrics", "confusion", "details"}}}``.
    """
    setup_logging()
    mne.set_log_level("WARNING")
    train, test = groups != held_out, groups == held_out
    out: dict[str, Any] = {"subject": int(held_out), "n_trials": int(test.sum()), "results": {}}
    for name, estimator in build_loso_models(cfg, X.shape[1], X.shape[2], sfreq, names).items():
        set_seeds(cfg.seed)
        data = X_aligned if name.startswith("ea_") else X
        model, y_pred, scores = _fit_and_test(
            clone(estimator), data[train], y[train], groups[train], data[test]
        )
        out["results"][name] = _result(y[test], y_pred, scores, _fold_details(model))
    log.info(
        "LOSO S%03d: %s",
        held_out,
        ", ".join(f"{m} {r['metrics']['accuracy']:.3f}" for m, r in out["results"].items()),
    )
    return out


def _eegnet_fold(
    cfg: Config,
    fold: int,
    train: np.ndarray,
    test: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    sfreq: float,
    threads: int,
) -> list[dict[str, Any]]:
    """Train one EEGNet on the training subjects and score every test subject separately."""
    setup_logging()
    mne.set_log_level("WARNING")
    torch.set_num_threads(threads)
    set_seeds(cfg.seed)
    net = build_loso_models(cfg, X.shape[1], X.shape[2], sfreq, ["eegnet"])["eegnet"]
    model, y_pred, scores = _fit_and_test(net, X[train], y[train], groups[train], X[test])
    details = {**_fold_details(model), "fold": fold}
    out = []
    for subject in np.unique(groups[test]):
        mask = groups[test] == subject
        out.append(
            {
                "subject": int(subject),
                "n_trials": int(mask.sum()),
                "results": {"eegnet": _result(y[test][mask], y_pred[mask], scores[mask], details)},
            }
        )
    log.info("EEGNet fold %d: %d test subjects", fold, len(out))
    return out


def evaluate_eegnet(
    cfg: Config,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    sfreq: float,
    n_jobs: int = -1,
) -> tuple[list[dict[str, Any]], str]:
    """EEGNet across subjects: LOSO for few subjects, otherwise GroupKFold over subjects.

    One EEGNet on ~4,000 trials takes about half an hour on one CPU core. LOSO
    on 106 subjects would mean 106 networks; with ``cross_subject.eegnet_outer_folds``
    = 5 every subject is still tested exactly once, by a network that never saw
    it (the scheme of Wang et al. 2020). With at most 10 subjects each subject
    gets its own network (true LOSO). Folds run in parallel (at most ``n_jobs``
    processes), each with ``cpu_count // workers`` PyTorch threads.

    Returns
    -------
    results : list of dict
        One entry per subject, as from :func:`evaluate_held_out_subject`.
    scheme : str
        ``"LeaveOneGroupOut"`` or ``"GroupKFold(k)"``.
    """
    n_subjects = len(np.unique(groups))
    k = cfg.cross_subject.eegnet_outer_folds
    splitter = LeaveOneGroupOut() if n_subjects <= 10 else GroupKFold(k)
    scheme = "LeaveOneGroupOut" if n_subjects <= 10 else f"GroupKFold({k})"
    splits = list(splitter.split(X, y, groups))
    cpus = os.cpu_count() or 1
    workers = min(len(splits), cpus if n_jobs < 1 else n_jobs)
    threads = max(1, cpus // workers)
    folds = Parallel(n_jobs=workers)(
        delayed(_eegnet_fold)(cfg, i, train, test, X, y, groups, sfreq, threads)
        for i, (train, test) in enumerate(splits)
    )
    return [subject for fold in folds for subject in fold], scheme


def _within_subject_table(cfg: Config, dataset_name: str, mode: str) -> pd.DataFrame | None:
    """Per-subject within-subject accuracies of the matching run, if it exists."""
    path = cfg.results_dir / dataset_name / mode / "metrics_per_subject.csv"
    return pd.read_csv(path) if path.is_file() else None


def _model_names(cfg: Config, settings: dict[str, Any] | None, eegnet: bool) -> list[str]:
    names = list(settings["models"]) if settings else list(CLASSICAL_MODELS) + ["eegnet"]
    if not cfg.cross_subject.euclidean_alignment:
        names = [n for n in names if n != "ea_csp_lda"]
    return [n for n in names if eegnet or n != "eegnet"]


def run_loso(
    cfg: Config,
    dataset_name: str,
    mode: str,
    *,
    eegnet: bool | None = None,
    n_jobs: int | None = None,
    output_dir: Path | None = None,
    protocol: str | None = None,
) -> dict[str, Any]:
    """Leave-one-subject-out evaluation of all models; writes tables, summary and figures.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    mode : {"quick", "full"}
        ``quick`` uses ``cross_subject.quick_subjects``, ``full`` all subjects.
    eegnet : bool | None
        Train EEGNet too; ``None`` follows ``cfg.eegnet.enabled``.
    n_jobs : int | None
        Parallel held-out subjects; ``None`` follows ``cfg.n_jobs``.
    output_dir : Path | None
        Defaults to ``results/<dataset>/loso-<mode>`` or, with a protocol,
        ``results/<dataset>/loso-<protocol>-<mode>``.
    protocol : str | None
        Name of a literature protocol in ``cross_subject.protocols`` (other
        window, band-pass, sessions and models) to compare with a published number.

    Returns
    -------
    dict
        The content of ``summary.json``.
    """
    dataset = cfg.dataset(dataset_name)
    settings = cfg.cross_subject.protocol(protocol) if protocol else None
    if settings and settings["dataset"] != dataset_name:
        raise ValueError(f"protocol {protocol} belongs to {settings['dataset']}")
    eegnet = cfg.eegnet.enabled if eegnet is None else eegnet
    n_jobs = cfg.n_jobs if n_jobs is None else n_jobs
    names = _model_names(cfg, settings, eegnet)
    run_name = f"loso-{protocol}-{mode}" if protocol else f"loso-{mode}"
    out = output_dir or cfg.results_dir / dataset_name / run_name
    subjects = cfg.cross_subject.subjects(dataset, mode)
    summary: dict[str, Any] = {
        "metadata": run_metadata(dataset=dataset_name, mode=mode, seed=cfg.seed, n_jobs=n_jobs)
    }
    summary["metadata"].update(
        evaluation="leave-one-subject-out", models=names, protocol=protocol, settings=settings
    )

    with timer() as total_time:
        download(dataset, subjects)
        loaded = Parallel(n_jobs=n_jobs)(
            delayed(load_subject_epochs)(cfg, dataset_name, s, settings) for s in subjects
        )
        valid = [s for s in loaded if s.excluded is None]
        excluded = [{"subject": s.subject, "reason": s.excluded} for s in loaded if s.excluded]
        if len(valid) < 3:
            raise RuntimeError("LOSO needs at least three valid subjects")
        X = np.concatenate([s.X for s in valid])
        y = np.concatenate([s.y for s in valid])
        groups = np.concatenate([np.full(len(s.y), s.subject) for s in valid])
        sfreq = valid[0].sfreq
        X_aligned = None
        if "ea_csp_lda" in names:
            X_aligned = np.concatenate([euclidean_alignment(s.X) for s in valid])
        log.info(
            "LOSO on %d subjects, %d trials, X %s, models %s", len(valid), len(y), X.shape, names
        )

        with timer() as fold_time:
            classical = [n for n in names if n in CLASSICAL_MODELS]
            per_fold = []
            if classical:
                per_fold = Parallel(n_jobs=n_jobs)(
                    delayed(evaluate_held_out_subject)(
                        cfg, s.subject, X, X_aligned, y, groups, sfreq, classical
                    )
                    for s in valid
                )
            if "eegnet" in names:
                eegnet_results, scheme = evaluate_eegnet(cfg, X, y, groups, sfreq, n_jobs)
                summary["metadata"]["eegnet_split"] = scheme
                by_subject = {r["subject"]: r for r in per_fold}
                for r in eegnet_results:
                    by_subject.setdefault(r["subject"], {**r, "results": {}})
                    by_subject[r["subject"]]["results"].update(r["results"])
                per_fold = [by_subject[s.subject] for s in valid]

        rows = [
            {"subject": f["subject"], "model": model, **r["metrics"], "n_trials": f["n_trials"]}
            for f in per_fold
            for model, r in f["results"].items()
        ]
        per_subject = pd.DataFrame(rows)
        comparison = comparison_table(per_subject)
        out.mkdir(parents=True, exist_ok=True)
        per_subject.to_csv(out / "metrics_per_subject.csv", index=False, float_format="%.4f")
        comparison.to_csv(out / "model_comparison.csv", index=False, float_format="%.4f")
        pd.DataFrame(excluded, columns=["subject", "reason"]).to_csv(
            out / "excluded_subjects.csv", index=False
        )
        if "csp_svm" in names:
            params = [
                {"subject": f["subject"], **f["results"]["csp_svm"]["details"]["best_params"]}
                for f in per_fold
            ]
            pd.DataFrame(params).to_csv(out / "hyperparameters.csv", index=False)

        n_trials = int(np.median([f["n_trials"] for f in per_fold]))
        alpha = cfg.evaluation.alpha
        threshold = binomial_chance_threshold(n_trials, alpha)
        summary.update(
            n_subjects=len(valid),
            subjects=[s.subject for s in valid],
            excluded_subjects=excluded,
            n_trials_total=int(len(y)),
            metrics=summarize(per_subject),
            group_vs_chance={
                model: wilcoxon_vs_chance(group["accuracy"].to_numpy())
                for model, group in per_subject.groupby("model", sort=False)
            },
            binomial_threshold={"n_trials": n_trials, "alpha": alpha, "accuracy": threshold},
            n_above_threshold={
                model: int((group["accuracy"] >= threshold).sum())
                for model, group in per_subject.groupby("model", sort=False)
            },
            model_comparison=comparison.to_dict(orient="records"),
            confusion={
                model: np.sum([f["results"][model]["confusion"] for f in per_fold], axis=0).tolist()
                for model in per_subject["model"].unique()
            },
        )

        # the within-subject runs use the default protocol only
        within = None if protocol else _within_subject_table(cfg, dataset_name, mode)
        if within is not None:
            paired = per_subject.merge(
                within[["subject", "model", "accuracy"]].rename(columns={"accuracy": "within"}),
                on=["subject", "model"],
            ).rename(columns={"accuracy": "loso"})
            paired[["subject", "model", "within", "loso"]].to_csv(
                out / "loso_vs_within.csv", index=False, float_format="%.4f"
            )
            summary["loso_vs_within"] = {
                model: paired_wilcoxon(group["loso"].to_numpy(), group["within"].to_numpy())
                for model, group in paired.groupby("model", sort=False)
            }
            plots.plot_loso_vs_within(paired, threshold, out / "figures" / "loso_vs_within.png")

        if len(names) > 1:
            plots.plot_model_comparison(
                per_subject, comparison, out / "figures" / "model_comparison.png"
            )
        best = max(summary["metrics"], key=lambda m: summary["metrics"][m]["accuracy"]["mean"])
        plots.plot_subject_accuracies(
            per_subject, best, threshold, alpha, out / "figures" / "subject_accuracy.png"
        )

    summary["runtime_seconds"] = {"folds": fold_time["seconds"], "total": total_time["seconds"]}
    write_json(out / "summary.json", summary)
    log.info("LOSO results written to %s", out)
    return summary
