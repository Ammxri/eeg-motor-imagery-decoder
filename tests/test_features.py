import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from mi_decoder import features
from mi_decoder.reference import run_reference_check


def _abs_cosine(a, b):
    return abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))


def test_class_covariance_is_trace_normalised(mi_arrays):
    X, y, _ = mi_arrays
    sigma = features.class_covariance(X[y == 0])
    assert sigma.shape == (8, 8)
    np.testing.assert_allclose(sigma, sigma.T)
    assert np.trace(sigma) == pytest.approx(1.0)


def test_csp_finds_the_built_in_variance_difference(mi_arrays):
    X, y, patterns = mi_arrays
    W, eigenvalues = features.csp_filters(X, y, n_components=2)
    assert eigenvalues[0] > 0.8  # class 0 dominates along the first filter
    assert eigenvalues[1] < 0.2  # class 1 dominates along the second filter
    A = features.csp_patterns(W, X)
    assert _abs_cosine(A[:, 0], patterns[:, 0]) > 0.95  # first pattern = source A
    assert _abs_cosine(A[:, 1], patterns[:, 1]) > 0.95  # second pattern = source B


def test_filters_are_taken_from_both_ends(mi_arrays):
    X, y, _ = mi_arrays
    _, eigenvalues = features.csp_filters(X, y, n_components=8)
    assert eigenvalues[0] == eigenvalues.max()
    assert eigenvalues[1] == eigenvalues.min()
    assert np.all((eigenvalues >= 0) & (eigenvalues <= 1))


def test_average_referenced_data_has_no_null_filter(mi_arrays):
    X, y, _ = mi_arrays
    X = X - X.mean(axis=1, keepdims=True)  # average reference → covariance of rank C − 1
    W, eigenvalues = features.csp_filters(X, y, n_components=8)
    assert W.shape == (8, 7)  # only C − 1 directions carry variance
    np.testing.assert_allclose(W.T @ np.ones(8), 0, atol=1e-8)  # (1, …, 1) is never a filter
    assert np.all((eigenvalues > -1e-9) & (eigenvalues < 1 + 1e-9))
    assert eigenvalues[0] > 0.8
    f = features.log_variance_features(X, W[:, :2])
    assert np.all(np.isfinite(f)) and f.std(axis=0).min() > 0.1  # no rounding-noise feature


def test_two_step_solution_matches_the_generalised_eigenproblem(mi_arrays):
    import scipy.linalg

    X, y, _ = mi_arrays
    W, eigenvalues = features.csp_filters(X, y, n_components=8)
    sigma_1 = features.class_covariance(X[y == 0])
    composite = sigma_1 + features.class_covariance(X[y == 1])
    np.testing.assert_allclose(sigma_1 @ W, composite @ W * eigenvalues, atol=1e-10)
    np.testing.assert_allclose(W.T @ composite @ W, np.eye(8), atol=1e-10)
    reference = np.sort(scipy.linalg.eigh(sigma_1, composite, eigvals_only=True))
    np.testing.assert_allclose(np.sort(eigenvalues), reference, atol=1e-10)


def test_log_variance_features_separate_the_classes(mi_arrays):
    X, y, _ = mi_arrays
    W, _ = features.csp_filters(X, y, n_components=2)
    f = features.log_variance_features(X, W)
    assert f.shape == (60, 2)
    assert f[y == 0, 0].mean() > f[y == 1, 0].mean()
    assert f[y == 1, 1].mean() > f[y == 0, 1].mean()


def test_mne_csp_in_a_pipeline_decodes_synthetic_data(mi_arrays):
    X, y, _ = mi_arrays
    clf = make_pipeline(features.make_csp(4), LinearDiscriminantAnalysis())
    scores = cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    assert scores.mean() > 0.9


def test_explicit_rank_gives_the_same_features(mi_arrays):
    X, y, _ = mi_arrays
    X = X - X.mean(axis=1, keepdims=True)  # average reference → rank C − 1 = 7
    estimated = features.make_csp(4).fit(X, y).transform(X)
    explicit_csp = features.make_csp(4, rank=7)
    assert explicit_csp.rank == {"eeg": 7}
    np.testing.assert_allclose(explicit_csp.fit(X, y).transform(X), estimated, rtol=1e-6)


@pytest.mark.data
def test_reference_reproduction_passes_gate_1(cfg):
    """FR-02 / Gate 1: within 0.05 of the documented 0.92."""
    result = run_reference_check(cfg.reference)
    assert result.n_epochs == 45
    assert result.passed, result.to_dict()
