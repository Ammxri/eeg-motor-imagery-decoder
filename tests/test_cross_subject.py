from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import make_mi_arrays
from sklearn.model_selection import GridSearchCV

from mi_decoder import cross_subject as cs


@pytest.fixture(scope="module")
def small_cfg(cfg):
    """A one-point SVM grid and a tiny EEGNet keep the synthetic LOSO test fast."""
    return replace(
        cfg,
        csp=replace(cfg.csp, grid_n_components=(2,), grid_reg=(None,)),
        svm=replace(cfg.svm, kernels=("linear",), C=(1.0,)),
        eegnet=replace(cfg.eegnet, max_epochs=3, patience=2),
        cross_subject=replace(cfg.cross_subject, inner_folds=2),
    )


def _three_subjects():
    """Same planted sources for every subject, but each one with its own amplitude scale."""
    X, y, groups = [], [], []
    for subject, scale in ((1, 1.0), (2, 3.0), (3, 0.5)):
        Xs, ys, _ = make_mi_arrays(n_per_class=20, seed=0)
        X.append(Xs * scale * 1e-5)
        y.append(ys)
        groups.append(np.full(len(ys), subject))
    return np.concatenate(X).astype(np.float32), np.concatenate(y), np.concatenate(groups)


def test_euclidean_alignment_whitens_each_subject():
    X, _, _ = make_mi_arrays(n_per_class=30, seed=1)
    X = X - X.mean(axis=1, keepdims=True)  # average reference → rank C − 1
    aligned = cs.euclidean_alignment(X * 7.0)
    mean_cov = np.einsum("nct,ndt->cd", aligned, aligned) / (aligned.shape[0] * aligned.shape[2])
    projector = np.eye(8) - np.ones((8, 8)) / 8  # identity on the C − 1 directions with variance
    np.testing.assert_allclose(mean_cov, projector, atol=1e-5)
    assert aligned.dtype == np.float32


def test_alignment_removes_a_scale_difference_between_subjects():
    X, _, groups = _three_subjects()
    aligned = np.concatenate([cs.euclidean_alignment(X[groups == s]) for s in (1, 2, 3)])
    power = [np.mean(aligned[groups == s] ** 2) for s in (1, 2, 3)]
    assert max(power) / min(power) < 1.01  # raw data differ by a factor 36 in power


def test_loso_models(small_cfg):
    names = ["csp_lda", "csp_svm", "eegnet", "ea_csp_lda"]
    built = cs.build_loso_models(small_cfg, 8, 160, 160.0, names)
    assert list(built) == names
    assert isinstance(built["csp_svm"], GridSearchCV)
    assert built["csp_svm"].cv.n_splits == 2
    assert built["csp_lda"].named_steps["csp"].rank == {"eeg": 7}
    assert cs._model_names(small_cfg, None, eegnet=False) == ["csp_lda", "csp_svm", "ea_csp_lda"]
    protocol = small_cfg.cross_subject.protocol("hewu2020")
    assert cs._model_names(small_cfg, protocol, eegnet=True) == ["csp_lda", "ea_csp_lda"]


def test_eegnet_is_tested_once_per_subject_on_unseen_data(small_cfg):
    X, y, groups = _three_subjects()
    results, scheme = cs.evaluate_eegnet(small_cfg, X, y, groups, 160.0)
    assert scheme == "LeaveOneGroupOut"  # three subjects: one network per held-out subject
    assert sorted(r["subject"] for r in results) == [1, 2, 3]
    assert all(r["n_trials"] == 40 for r in results)
    assert {r["results"]["eegnet"]["details"]["fold"] for r in results} == {0, 1, 2}


def test_held_out_subject_never_enters_training(small_cfg, monkeypatch):
    X, y, groups = _three_subjects()
    seen = []
    original = cs.clone

    def spy_clone(estimator):
        model = original(estimator)
        fit = model.fit

        def recording_fit(data, labels, **kwargs):
            seen.append(len(labels))
            return fit(data, labels, **kwargs)

        model.fit = recording_fit
        return model

    monkeypatch.setattr(cs, "clone", spy_clone)
    aligned = np.concatenate([cs.euclidean_alignment(X[groups == s]) for s in (1, 2, 3)])
    names = ["csp_lda", "csp_svm", "ea_csp_lda"]
    out = cs.evaluate_held_out_subject(small_cfg, 2, X, aligned, y, groups, 160.0, names)
    assert seen == [80, 80, 80]  # 2 of 3 subjects × 40 trials, for every model
    assert out["n_trials"] == 40
    assert set(out["results"]) == {"csp_lda", "csp_svm", "ea_csp_lda"}
    assert out["results"]["csp_svm"]["details"]["best_params"]["csp__n_components"] == 2
    assert out["results"]["ea_csp_lda"]["metrics"]["accuracy"] > 0.8


@pytest.mark.data
@pytest.mark.slow
def test_run_loso_on_three_physionet_subjects(small_cfg, tmp_path):
    cfg = replace(
        small_cfg,
        cross_subject=replace(
            small_cfg.cross_subject,
            quick_subjects={
                "physionet": [1, 2, 3],
                "bnci2014_001": [1, 2, 3],
            },
        ),
    )
    summary = cs.run_loso(cfg, "physionet", "quick", eegnet=True, n_jobs=1, output_dir=tmp_path)
    assert summary["n_subjects"] == 3
    table = pd.read_csv(tmp_path / "metrics_per_subject.csv")
    assert set(table["model"]) == {"csp_lda", "csp_svm", "eegnet", "ea_csp_lda"}
    assert (table["n_trials"] == 45).all()
    for name in ("summary.json", "model_comparison.csv", "hyperparameters.csv"):
        assert (tmp_path / name).is_file()
    assert (tmp_path / "figures" / "subject_accuracy.png").is_file()
