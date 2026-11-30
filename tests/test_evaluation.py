from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import PredefinedSplit, StratifiedKFold
from sklearn.pipeline import Pipeline

from mi_decoder import evaluation as ev
from mi_decoder import models


class SpyTransformer(TransformerMixin, BaseEstimator):
    """Records which trials every fit call receives; passes data through unchanged."""

    seen: ClassVar[list[set[bytes]]] = []

    def fit(self, X, y=None):
        SpyTransformer.seen.append({epoch.tobytes() for epoch in X})
        return self

    def transform(self, X):
        return X


def _outer_cv(cfg):
    return ev.make_outer_cv(cfg.dataset("physionet"), cfg.evaluation, np.zeros(60, dtype=int))


def test_outer_cv_per_dataset(cfg):
    assert isinstance(_outer_cv(cfg), StratifiedKFold)
    sessions = np.array([0] * 4 + [1] * 3)
    split = ev.make_outer_cv(cfg.dataset("bnci2014_001"), cfg.evaluation, sessions)
    assert isinstance(split, PredefinedSplit)
    ((train, test),) = list(split.split())
    assert train.tolist() == [0, 1, 2, 3]
    assert test.tolist() == [4, 5, 6]


def test_metrics_for_perfect_and_inverted_predictions():
    y = np.array([0, 0, 1, 1])
    perfect = ev.compute_metrics(y, y, y.astype(float))
    assert perfect == {"accuracy": 1.0, "balanced_accuracy": 1.0, "kappa": 1.0, "roc_auc": 1.0}
    inverted = ev.compute_metrics(y, 1 - y, 1.0 - y)
    assert inverted["accuracy"] == 0.0
    assert inverted["kappa"] == -1.0
    assert inverted["roc_auc"] == 0.0


def test_cross_validation_on_synthetic_data(cfg, mi_arrays):
    X, y, _ = mi_arrays
    result = ev.cross_validate_model(models.make_lda_pipeline(), X, y, _outer_cv(cfg))
    assert len(result.fold_metrics) == 5
    assert result.metrics["accuracy"] > 0.9
    assert result.confusion.sum() == len(y)
    assert set(result.metrics) == set(ev.METRICS)


@pytest.mark.parametrize("model_name", ["csp_lda", "csp_svm"])
def test_csp_never_sees_test_trials(cfg, mi_arrays, model_name):
    """FR-05 / NFR-07: every fit (outer and inner) uses training trials of one outer fold only."""
    X, y, _ = mi_arrays
    estimator = models.build_classical_models(cfg.csp, cfg.svm, 42)[model_name]
    if model_name == "csp_lda":
        estimator = Pipeline([("spy", SpyTransformer()), *estimator.steps])
    else:
        estimator.estimator = Pipeline([("spy", SpyTransformer()), *estimator.estimator.steps])
    SpyTransformer.seen.clear()
    cv = _outer_cv(cfg)
    ev.cross_validate_model(estimator, X, y, cv)

    train_sets = [{X[i].tobytes() for i in train} for train, _ in cv.split(X, y)]
    assert len(SpyTransformer.seen) >= 5
    for fitted_on in SpyTransformer.seen:
        assert any(fitted_on <= train for train in train_sets), "a fit saw test trials"
        assert len(fitted_on) < len(y)


def test_nested_svm_keeps_its_choices(cfg, mi_arrays):
    X, y, _ = mi_arrays
    result = ev.cross_validate_model(
        models.make_nested_svm(cfg.csp, cfg.svm, 42), X, y, _outer_cv(cfg)
    )
    assert all("best_params" in fold for fold in result.details)


def test_permutation_test_detects_real_and_random_structure(cfg, mi_arrays):
    X, y, _ = mi_arrays
    cv = _outer_cv(cfg)
    real = ev.permutation_test(models.make_lda_pipeline(), X, y, cv, 19, random_state=0)
    assert real.pvalue == pytest.approx(1 / 20)
    assert real.accuracy > real.null_95
    rng = np.random.default_rng(1)
    noise = ev.permutation_test(
        models.make_lda_pipeline(), rng.standard_normal(X.shape), y, cv, 19, random_state=0
    )
    assert noise.pvalue > 0.05


def test_binomial_threshold():
    t45 = ev.binomial_chance_threshold(45)
    assert 0.6 < t45 < 0.7
    assert ev.binomial_chance_threshold(500) < t45  # more trials → lower bar
    assert ev.binomial_chance_threshold(45, alpha=0.01) > t45


def test_group_tests():
    above = ev.wilcoxon_vs_chance(np.array([0.62, 0.7, 0.81, 0.66, 0.59, 0.75, 0.9, 0.64]))
    assert above["pvalue"] < 0.01
    around = ev.wilcoxon_vs_chance(np.array([0.48, 0.53, 0.51, 0.47, 0.5, 0.52, 0.49, 0.46]))
    assert around["pvalue"] > 0.05
    same = ev.paired_wilcoxon(np.array([0.6, 0.7]), np.array([0.6, 0.7]))
    assert same["pvalue"] == 1.0
    diff = ev.paired_wilcoxon(np.linspace(0.6, 0.9, 10), np.linspace(0.5, 0.8, 10))
    assert diff["n_first_better"] == 10
    assert diff["mean_difference"] == pytest.approx(0.1)


def test_summarize():
    df = pd.DataFrame(
        {
            "subject": [1, 2, 1, 2],
            "model": ["a", "a", "b", "b"],
            **{m: [0.6, 0.8, 0.5, 0.7] for m in ev.METRICS},
        }
    )
    summary = ev.summarize(df)
    assert summary["a"]["accuracy"]["mean"] == pytest.approx(0.7)
    assert summary["b"]["roc_auc"]["median"] == pytest.approx(0.6)
    assert summary["a"]["kappa"]["sd"] == pytest.approx(np.std([0.6, 0.8], ddof=1))


def test_sliding_window_finds_when_the_signal_starts(cfg):
    from conftest import make_mi_arrays

    X, y, _ = make_mi_arrays(n_times=320, strength=4.0)
    rng = np.random.default_rng(0)
    X[:, :, :160] = rng.standard_normal(X[:, :, :160].shape)  # no class information before t = 0
    times = np.arange(320) / 160.0 - 1.0  # −1 … 1 s
    centers, accuracy = ev.sliding_window_accuracy(
        models.make_lda_pipeline(2), X, y, times, _outer_cv(cfg), window=0.5, step=0.25
    )
    assert accuracy[centers > 0.25].min() > 0.85
    assert accuracy[centers < -0.25].max() < 0.75
