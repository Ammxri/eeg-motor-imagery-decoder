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
