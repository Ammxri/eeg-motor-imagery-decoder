"""Classification pipelines.

Every data-driven step sits inside one scikit-learn ``Pipeline``. Cross-
validation clones and fits the whole pipeline on the training folds only, so
CSP, scaler and classifier never see a test trial.

* Baseline: CSP + LDA with the fixed settings of the MNE example.
* Main model: CSP + StandardScaler + SVM; CSP and SVM settings are chosen by an
  inner ``GridSearchCV`` (nested cross-validation).
* Deep-learning comparison: EEGNet (braindecode), trained on the same epochs
  and the same outer folds.
* Riemannian comparison (step-14): every trial becomes its covariance matrix;
  MDM assigns the class with the nearest Riemannian mean, TS + LR maps the
  matrices into the tangent space and trains a logistic regression there.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from braindecode import EEGClassifier
from braindecode.models import EEGNet
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from skorch.callbacks import EarlyStopping
from skorch.dataset import ValidSplit

from mi_decoder.config import CSPConfig, EEGNetConfig, SVMConfig
from mi_decoder.features import make_csp


def make_lda_pipeline(
    n_components: int = 4, reg: str | None = None, rank: int | None = None
) -> Pipeline:
    """CSP + linear discriminant analysis (baseline).

    Parameters
    ----------
    n_components : int
        Number of CSP filters.
    reg : str | None
        CSP covariance regularisation.
    rank : int | None
        Data rank passed to CSP (C − 1 after the average reference).

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``csp`` → ``lda``.
    """
    return Pipeline(
        [("csp", make_csp(n_components, reg, rank)), ("lda", LinearDiscriminantAnalysis())]
    )


def make_svm_pipeline(
    n_components: int = 4,
    reg: str | None = None,
    kernel: str = "linear",
    C: float = 1.0,
    rank: int | None = None,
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
    rank : int | None
        Data rank passed to CSP.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``csp`` → ``scaler`` → ``svm``.
    """
    return Pipeline(
        [
            ("csp", make_csp(n_components, reg, rank)),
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


def make_nested_svm(
    csp: CSPConfig, svm: SVMConfig, random_state: int, rank: int | None = None
) -> GridSearchCV:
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
    rank : int | None
        Data rank passed to CSP.

    Returns
    -------
    sklearn.model_selection.GridSearchCV
        Refits the best combination on the whole training fold.
    """
    inner_cv = StratifiedKFold(svm.inner_folds, shuffle=True, random_state=random_state)
    return GridSearchCV(
        make_svm_pipeline(rank=rank),
        svm_param_grid(csp, svm),
        cv=inner_cv,
        scoring="accuracy",
        refit=True,
        n_jobs=1,
        error_score="raise",
    )


def _to_microvolts(X: np.ndarray) -> np.ndarray:
    """Volts → microvolts as float32: networks train badly on values around 1e-5."""
    return (X * 1e6).astype(np.float32)


def make_eegnet(
    n_chans: int, n_times: int, sfreq: float, cfg: EEGNetConfig, random_state: int
) -> Pipeline:
    """EEGNet (Lawhern et al. 2018) as a scikit-learn compatible estimator.

    EEGNet learns its own temporal filters (≈ band-pass), depthwise spatial
    filters (≈ CSP) and a classifier in one network. A validation split is
    taken from the *training* data passed to ``fit`` (i.e. from the outer
    training fold), and early stopping on its loss restores the best epoch.

    Parameters
    ----------
    n_chans, n_times : int
        Shape of one epoch (C × T).
    sfreq : float
        Sampling rate; the temporal kernel covers half a second (64 samples at
        128 Hz in the original paper).
    cfg : EEGNetConfig
        Training settings.
    random_state : int
        Seed of the validation split.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``to_microvolts`` → ``eegnet``.
    """
    net = EEGClassifier(
        EEGNet,
        module__n_chans=n_chans,
        module__n_outputs=2,
        module__n_times=n_times,
        module__kernel_length=int(sfreq // 2),
        module__drop_prob=cfg.drop_prob,
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=torch.optim.AdamW,
        optimizer__lr=cfg.learning_rate,
        optimizer__weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        train_split=ValidSplit(cfg.valid_fraction, stratified=True, random_state=random_state),
        callbacks=[
            (
                "early_stopping",
                EarlyStopping(monitor="valid_loss", patience=cfg.patience, load_best=True),
            )
        ],
        iterator_train__drop_last=False,
        device="cpu",
        verbose=0,
    )
    return Pipeline([("to_microvolts", FunctionTransformer(_to_microvolts)), ("eegnet", net)])


def _volts_to_microvolts64(X: np.ndarray) -> np.ndarray:
    """Volts → microvolts in float64: covariances of 1e-10 V² are awkward to invert."""
    return np.asarray(X, dtype=np.float64) * 1e6


def make_mdm(covariance: str = "oas") -> Pipeline:
    """Covariance matrix + minimum distance to the Riemannian class means (Barachant et al. 2012).

    Each trial X ∈ ℝ^(C × T) becomes Σ = X Xᵀ / T (with shrinkage). MDM computes
    the Riemannian mean of each class on the training fold and assigns a test
    trial to the class whose mean is nearest in the affine-invariant metric
    δ(Σ₁, Σ₂) = ‖log(Σ₁^(−1/2) Σ₂ Σ₁^(−1/2))‖_F. No hyperparameters.

    Parameters
    ----------
    covariance : str
        pyriemann covariance estimator. ``"oas"`` shrinks towards a scaled
        identity, which makes the rank-(C − 1) covariances of average-referenced
        EEG positive definite; the plain estimate would break the matrix logarithm.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``to_microvolts`` → ``cov`` → ``mdm``.
    """
    return Pipeline(
        [
            ("to_microvolts", FunctionTransformer(_volts_to_microvolts64)),
            ("cov", Covariances(estimator=covariance)),
            ("mdm", MDM(metric="riemann")),
        ]
    )


def make_ts_lr(covariance: str = "oas", C: float = 1.0) -> Pipeline:
    """Covariance + tangent space + logistic regression ("TS + LR" in MOABB).

    The covariances are mapped into the tangent space at their Riemannian mean
    on the training fold, S = log(Σ_ref^(−1/2) Σ Σ_ref^(−1/2)); the upper
    triangle of S (C(C + 1)/2 numbers, off-diagonal ones weighted by √2) is an
    ordinary vector, on which an L2-regularised logistic regression is trained.

    Parameters
    ----------
    covariance : str
        pyriemann covariance estimator (see :func:`make_mdm`).
    C : float
        Inverse regularisation strength of the logistic regression.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``to_microvolts`` → ``cov`` → ``ts`` → ``lr``.
    """
    return Pipeline(
        [
            ("to_microvolts", FunctionTransformer(_volts_to_microvolts64)),
            ("cov", Covariances(estimator=covariance)),
            ("ts", TangentSpace(metric="riemann")),
            ("lr", LogisticRegression(C=C, max_iter=1000)),
        ]
    )


def build_classical_models(
    csp: CSPConfig, svm: SVMConfig, random_state: int, rank: int | None = None
) -> dict[str, BaseEstimator]:
    """Return the unfitted baseline and main model, keyed by their report names."""
    return {
        "csp_lda": make_lda_pipeline(csp.n_components, csp.reg, rank),
        "csp_svm": make_nested_svm(csp, svm, random_state, rank),
    }
