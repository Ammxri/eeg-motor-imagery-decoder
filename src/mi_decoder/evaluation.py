"""Cross-validation, metrics, permutation tests and group statistics.

Within one subject, every model is evaluated on the same outer folds. Across
subjects, the per-subject accuracies are the unit of analysis: they are tested
against chance (Wilcoxon signed-rank) and compared between models (paired
Wilcoxon).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import (
    BaseCrossValidator,
    PredefinedSplit,
    StratifiedKFold,
    permutation_test_score,
)

from mi_decoder.config import DatasetConfig, EvaluationConfig

#: Metrics reported for every model and subject.
METRICS = ("accuracy", "balanced_accuracy", "kappa", "roc_auc")


def make_outer_cv(
    dataset: DatasetConfig, evaluation: EvaluationConfig, session_index: np.ndarray
) -> BaseCrossValidator:
    """Return the outer split for a dataset.

    Parameters
    ----------
    dataset : DatasetConfig
        ``evaluation == "cv"``: stratified k-fold within the subject.
        ``evaluation == "session"``: train on the first, test on the second session.
    evaluation : EvaluationConfig
        Number of folds and seed.
    session_index : ndarray, shape (n_epochs,)
        Session number (0, 1, …) of every trial.

    Returns
    -------
    sklearn.model_selection.BaseCrossValidator
        ``StratifiedKFold`` or ``PredefinedSplit``.
    """
    if dataset.evaluation == "cv":
        return StratifiedKFold(
            evaluation.outer_folds, shuffle=True, random_state=evaluation.random_state
        )
    # PredefinedSplit: −1 = always in training, 0 = test set of the single split
    test_fold = np.where(session_index == 0, -1, 0)
    return PredefinedSplit(test_fold)


def decision_scores(model: BaseEstimator, X: np.ndarray) -> np.ndarray:
    """Continuous score for the class ``1`` (``right``), used for ROC-AUC."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    return np.asarray(model.predict_proba(X))[:, 1]


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, float]:
    """Accuracy, balanced accuracy, Cohen's kappa and ROC-AUC of one test fold."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


@dataclass
class CVResult:
    """Outcome of one model on one subject."""

    fold_metrics: list[dict[str, float]]
    confusion: np.ndarray
    details: list[dict[str, Any]] = field(default_factory=list)

    @property
    def metrics(self) -> dict[str, float]:
        """Mean of every metric over the outer folds."""
        return {m: float(np.mean([fold[m] for fold in self.fold_metrics])) for m in METRICS}


def _fold_details(model: BaseEstimator) -> dict[str, Any]:
    """Information worth keeping from a fitted model, e.g. chosen hyperparameters."""
    details: dict[str, Any] = {}
    if hasattr(model, "best_params_"):
        details["best_params"] = model.best_params_
    final_step = model.steps[-1][1] if hasattr(model, "steps") else model
    history = getattr(final_step, "history", None)  # skorch networks (EEGNet)
    if history is not None and len(history) > 0:
        details["history"] = {
            "train_loss": [float(v) for v in history[:, "train_loss"]],
            "valid_loss": [float(v) for v in history[:, "valid_loss"]],
        }
    return details


def cross_validate_model(
    estimator: BaseEstimator, X: np.ndarray, y: np.ndarray, cv: BaseCrossValidator
) -> CVResult:
    """Fit a fresh copy of the estimator on each training fold and score its test fold.

    Parameters
    ----------
    estimator : BaseEstimator
        Unfitted pipeline (cloned for every fold).
    X : ndarray, shape (n_epochs, C, T)
        Epochs of one subject.
    y : ndarray, shape (n_epochs,)
        Labels 0/1.
    cv : BaseCrossValidator
        Outer split from :func:`make_outer_cv`.

    Returns
    -------
    CVResult
        Metrics per fold, summed confusion matrix and per-fold details.
    """
    fold_metrics, details = [], []
    confusion = np.zeros((2, 2), dtype=int)
    for train, test in cv.split(X, y):
        model = clone(estimator).fit(X[train], y[train])
        y_pred = model.predict(X[test])
        fold_metrics.append(compute_metrics(y[test], y_pred, decision_scores(model, X[test])))
        confusion += confusion_matrix(y[test], y_pred, labels=[0, 1])
        details.append(_fold_details(model))
    return CVResult(fold_metrics=fold_metrics, confusion=confusion, details=details)


@dataclass(frozen=True)
class PermutationResult:
    """Accuracy, the null distribution's summary and the permutation p-value."""

    accuracy: float
    null_mean: float
    null_95: float
    pvalue: float


def permutation_test(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: BaseCrossValidator,
    n_permutations: int,
    random_state: int,
) -> PermutationResult:
    """Test whether one subject's accuracy is better than chance.

    The labels are shuffled ``n_permutations`` times and the whole cross-
    validation is repeated each time. The p-value is the share of shuffles that
    score at least as well as the true labels: (k + 1) / (n_permutations + 1).
    """
    score, null, pvalue = permutation_test_score(
        estimator,
        X,
        y,
        cv=cv,
        n_permutations=n_permutations,
        random_state=random_state,
        scoring="accuracy",
        n_jobs=1,
    )
    return PermutationResult(
        accuracy=float(score),
        null_mean=float(np.mean(null)),
        null_95=float(np.quantile(null, 0.95)),
        pvalue=float(pvalue),
    )


def binomial_chance_threshold(n_trials: int, alpha: float = 0.05, chance: float = 0.5) -> float:
    """Smallest accuracy that is significant for ``n_trials`` independent guesses.

    With few trials, 0.5 is not a safe bar: by luck alone a classifier often
    reaches 0.6 on 45 trials. The threshold is the smallest k/n with
    P(X ≥ k) ≤ alpha for X ~ Binomial(n, chance) (Combrisson & Jerbi 2015).
    """
    k = stats.binom.ppf(1 - alpha, n_trials, chance) + 1
    return float(k / n_trials)


def wilcoxon_vs_chance(scores: np.ndarray, chance: float = 0.5) -> dict[str, float]:
    """Test with a one-sided Wilcoxon signed-rank test whether the group is above chance."""
    scores = np.asarray(scores, dtype=float)
    result = stats.wilcoxon(scores - chance, alternative="greater")
    return {
        "n_subjects": int(len(scores)),
        "statistic": float(result.statistic),
        "pvalue": float(result.pvalue),
        "chance": chance,
    }


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided paired Wilcoxon test between two models over the same subjects."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    differences = a - b
    if np.allclose(differences, 0):
        pvalue, statistic = 1.0, 0.0
    else:
        result = stats.wilcoxon(a, b)
        pvalue, statistic = float(result.pvalue), float(result.statistic)
    return {
        "n_subjects": int(len(a)),
        "mean_difference": float(differences.mean()),
        "median_difference": float(np.median(differences)),
        "n_first_better": int(np.sum(differences > 0)),
        "n_second_better": int(np.sum(differences < 0)),
        "statistic": statistic,
        "pvalue": pvalue,
    }


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values for a family of tests.

    Sort the m p-values; the k-th smallest (k = 0, 1, …) is multiplied by m − k,
    and the adjusted values are made non-decreasing in that order and capped at 1.
    Rejecting every test with an adjusted p below alpha keeps the chance of even
    one false positive in the family at most alpha (Holm 1979).
    """
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def summarize(per_subject: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Mean ± SD, median, min and max of every metric, per model.

    Parameters
    ----------
    per_subject : DataFrame
        One row per subject and model with columns ``model`` and :data:`METRICS`.

    Returns
    -------
    dict
        ``{model: {metric: {"mean", "sd", "median", "min", "max"}}}``.
    """
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for model, group in per_subject.groupby("model", sort=False):
        summary[str(model)] = {
            metric: {
                "mean": float(group[metric].mean()),
                "sd": float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0,
                "median": float(group[metric].median()),
                "min": float(group[metric].min()),
                "max": float(group[metric].max()),
            }
            for metric in METRICS
        }
    return summary


def sliding_window_accuracy(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
    cv: BaseCrossValidator,
    window: float,
    step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy over time: cross-validate the estimator in short sliding windows.

    Parameters
    ----------
    estimator : BaseEstimator
        Usually CSP + LDA.
    X : ndarray, shape (n_epochs, C, T)
        Epochs over the whole display window (e.g. −1 to 4 s).
    y : ndarray, shape (n_epochs,)
        Labels.
    times : ndarray, shape (T,)
        Time of every sample in seconds relative to the cue.
    cv : BaseCrossValidator
        Outer split (the same folds as the main evaluation).
    window, step : float
        Window length and step in seconds (0.5 and 0.1 by default).

    Returns
    -------
    centers : ndarray
        Window centres in seconds.
    accuracy : ndarray
        Mean test accuracy per window.
    """
    sfreq = 1.0 / (times[1] - times[0])
    width, hop = int(round(window * sfreq)), int(round(step * sfreq))
    starts = np.arange(0, X.shape[2] - width + 1, hop)
    centers, accuracy = [], []
    for start in starts:
        segment = X[:, :, start : start + width]
        result = cross_validate_model(estimator, segment, y, cv)
        centers.append(times[start] + window / 2)
        accuracy.append(result.metrics["accuracy"])
    return np.array(centers), np.array(accuracy)
