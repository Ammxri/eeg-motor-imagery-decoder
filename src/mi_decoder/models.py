"""Classification pipelines.

Every data-driven step sits inside one scikit-learn ``Pipeline``. Cross-
validation clones and fits the whole pipeline on the training folds only, so
CSP, scaler and classifier never see a test trial.

* Baseline: CSP + LDA with the fixed settings of the MNE example.
* Main model: CSP + StandardScaler + SVM; CSP and SVM settings are chosen by an
  inner ``GridSearchCV`` (nested cross-validation).
"""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mi_decoder.config import CSPConfig, SVMConfig
from mi_decoder.features import make_csp


def make_lda_pipeline(n_components: int = 4, reg: str | None = None) -> Pipeline:
    """CSP + linear discriminant analysis (baseline).

    Parameters
    ----------
    n_components : int
        Number of CSP filters.
    reg : str | None
        CSP covariance regularisation.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``csp`` → ``lda``.
    """
    return Pipeline([("csp", make_csp(n_components, reg)), ("lda", LinearDiscriminantAnalysis())])


def make_svm_pipeline(
    n_components: int = 4, reg: str | None = None, kernel: str = "linear", C: float = 1.0
) -> Pipeline:
    """CSP + StandardScaler + support vector machine.

    The scaler puts all log-variance features on the same scale; the SVM's
    margin (and the RBF kernel's distances) depend on that scale.

    Parameters
    ----------
    n_components : int
        Number of CSP filters.
    reg : str | None
        CSP covariance regularisation.
    kernel : {"linear", "rbf"}
        SVM kernel.
    C : float
        Penalty for training errors; small C = wide margin, more regularisation.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``csp`` → ``scaler`` → ``svm``.
    """
    return Pipeline(
        [
            ("csp", make_csp(n_components, reg)),
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel=kernel, C=C)),
        ]
    )


def svm_param_grid(csp: CSPConfig, svm: SVMConfig) -> dict[str, list[Any]]:
    """Search space of the inner cross-validation (36 combinations by default)."""
    return {
        "csp__n_components": list(csp.grid_n_components),
        "csp__reg": list(csp.grid_reg),
        "svm__kernel": list(svm.kernels),
        "svm__C": list(svm.C),
    }


def make_nested_svm(csp: CSPConfig, svm: SVMConfig, random_state: int) -> GridSearchCV:
    """CSP + SVM whose hyperparameters are chosen on the training data only.

    Used as an estimator inside the outer cross-validation, this gives nested
    cross-validation: the inner ``StratifiedKFold`` splits only the outer
    training fold, the outer test fold stays untouched until the final score.

    Parameters
    ----------
    csp, svm : CSPConfig, SVMConfig
        Grids for the CSP and the SVM.
    random_state : int
        Seed of the inner fold shuffling.

    Returns
    -------
    sklearn.model_selection.GridSearchCV
        Refits the best combination on the whole training fold.
    """
    inner_cv = StratifiedKFold(svm.inner_folds, shuffle=True, random_state=random_state)
    return GridSearchCV(
        make_svm_pipeline(),
        svm_param_grid(csp, svm),
        cv=inner_cv,
        scoring="accuracy",
        refit=True,
        n_jobs=1,
        error_score="raise",
    )


def build_classical_models(
    csp: CSPConfig, svm: SVMConfig, random_state: int
) -> dict[str, BaseEstimator]:
    """Return the unfitted baseline and main model, keyed by their report names."""
    return {
        "csp_lda": make_lda_pipeline(csp.n_components, csp.reg),
        "csp_svm": make_nested_svm(csp, svm, random_state),
    }
