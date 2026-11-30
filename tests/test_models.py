import numpy as np
from sklearn.model_selection import train_test_split

from mi_decoder import models


def test_lda_pipeline_uses_the_baseline_settings(cfg):
    clf = models.make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg)
    assert [name for name, _ in clf.steps] == ["csp", "lda"]
    assert clf.named_steps["csp"].n_components == 4
    assert clf.named_steps["csp"].reg is None


def test_svm_grid_matches_the_prd(cfg):
    grid = models.svm_param_grid(cfg.csp, cfg.svm)
    assert grid == {
        "csp__n_components": [2, 4, 6],
        "csp__reg": [None, "ledoit_wolf"],
        "svm__kernel": ["linear", "rbf"],
        "svm__C": [0.1, 1.0, 10.0],
    }
    assert np.prod([len(v) for v in grid.values()]) == 36


def test_nested_svm_selects_from_the_grid_and_decodes(cfg, mi_arrays):
    X, y, _ = mi_arrays
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)
    search = models.make_nested_svm(cfg.csp, cfg.svm, random_state=42)
    search.fit(X_train, y_train)
    grid = models.svm_param_grid(cfg.csp, cfg.svm)
    for key, value in search.best_params_.items():
        assert value in grid[key]
    assert search.score(X_test, y_test) > 0.85
    assert search.decision_function(X_test).shape == (len(y_test),)


def test_build_classical_models_names(cfg):
    built = models.build_classical_models(cfg.csp, cfg.svm, 42)
    assert list(built) == ["csp_lda", "csp_svm"]


def test_eegnet_trains_with_early_stopping_and_predicts(cfg, mi_arrays):
    from dataclasses import replace

    from mi_decoder.evaluation import _fold_details
    from mi_decoder.utils import set_seeds

    X, y, _ = mi_arrays
    X = X * 1e-5  # volts, like real EEG
    small = replace(cfg.eegnet, max_epochs=12, patience=4, batch_size=8)
    set_seeds(0)
    net = models.make_eegnet(8, X.shape[2], 160.0, small, random_state=0)
    assert net.named_steps["eegnet"].module__kernel_length == 80  # half a second at 160 Hz
    net.fit(X, y)
    proba = net.predict_proba(X)
    assert proba.shape == (60, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    history = _fold_details(net)["history"]
    assert 1 <= len(history["train_loss"]) <= 12
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert models._to_microvolts(np.ones((1, 1, 1)) * 1e-6).dtype == np.float32
