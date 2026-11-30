r"""Common Spatial Patterns (CSP).

CSP finds spatial filters w ∈ ℝ^C (one weight per channel) so that the filtered
signal wᵀX has a large variance for one class and a small variance for the
other. Notation follows the (d × N) convention: an epoch is X ∈ ℝ^(C × T).

The pipelines use MNE's implementation (:func:`make_csp`). The functions
:func:`class_covariance`, :func:`csp_filters` and :func:`log_variance_features`
implement the textbook formulas in plain NumPy so that each step can be read,
tested and derived on a whiteboard:

.. math::

    \Sigma_k = \frac{1}{n_k} \sum_{i \in k} \frac{X_i X_i^\top}{\operatorname{tr}(X_i X_i^\top)},
    \qquad
    \Sigma_1 w = \lambda (\Sigma_1 + \Sigma_2) w,
    \qquad
    f_j = \log \frac{\operatorname{var}(w_j^\top X)}{\sum_m \operatorname{var}(w_m^\top X)}
"""

from __future__ import annotations

import numpy as np
from mne.decoding import CSP


def make_csp(n_components: int = 4, reg: str | float | None = None, rank: int | None = None) -> CSP:
    """Create MNE's CSP transformer with log-variance features.

    Parameters
    ----------
    n_components : int
        Number of spatial filters (and features) to keep.
    reg : str | float | None
        Covariance regularisation, e.g. ``None`` or ``"ledoit_wolf"``.
    rank : int | None
        Rank of the data, e.g. C − 1 after the average reference. ``None`` lets
        MNE estimate it, which costs an SVD in every fit (about 2/3 of the time).

    Returns
    -------
    mne.decoding.CSP
        Unfitted transformer: ``(n_epochs, C, T)`` → ``(n_epochs, n_components)``.
    """
    return CSP(
        n_components=n_components,
        reg=reg,
        log=True,
        norm_trace=False,
        rank=None if rank is None else {"eeg": rank},
    )


def class_covariance(X: np.ndarray) -> np.ndarray:
    """Average trace-normalised spatial covariance of the epochs of one class.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, C, T)
        Band-pass filtered epochs of one class.

    Returns
    -------
    ndarray, shape (C, C)
        Σ_k = 1/n_k Σ_i X_i X_iᵀ / tr(X_i X_iᵀ).
    """
    covs = np.einsum("nct,ndt->ncd", X, X)  # X_i X_iᵀ for every epoch i
    traces = np.trace(covs, axis1=1, axis2=2)
    return (covs / traces[:, np.newaxis, np.newaxis]).mean(axis=0)


def csp_filters(
    X: np.ndarray, y: np.ndarray, n_components: int = 4, tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray]:
    """Compute CSP filters by solving the generalised eigenvalue problem.

    Solves Σ_1 w = λ (Σ_1 + Σ_2) w. The eigenvalue λ ∈ [0, 1] is the share of
    variance that class 1 (``y == 0``) has along w. Filters with λ close to 1
    or close to 0 separate the classes best, so they are taken alternately from
    both ends of the spectrum.

    The problem is solved in two steps, which also works when Σ_1 + Σ_2 is
    singular (rank C − 1 after the average reference):

    1. Whitening: Σ_1 + Σ_2 = U D Uᵀ. Keep the r directions that carry variance
       (D > tol · max D) and set P = U_r D_r^(−1/2), so that Pᵀ (Σ_1 + Σ_2) P = I.
    2. Rotation: Pᵀ Σ_1 P = B Λ Bᵀ. The filters are W = P B, the eigenvalues Λ.

    Directions without variance, such as (1, 1, …, 1) after the average
    reference, never become filters.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, C, T)
        Band-pass filtered training epochs.
    y : ndarray, shape (n_epochs,)
        Labels 0 and 1.
    n_components : int
        Number of filters to return (at most the rank r).
    tol : float
        Relative threshold below which a direction counts as empty.

    Returns
    -------
    W : ndarray, shape (C, n_components)
        Spatial filters as columns, scaled so that wᵀ (Σ_1 + Σ_2) w = 1.
    eigenvalues : ndarray, shape (n_components,)
        λ of each returned filter.
    """
    sigma_1 = class_covariance(X[y == 0])
    sigma_2 = class_covariance(X[y == 1])
    variances, directions = np.linalg.eigh(sigma_1 + sigma_2)
    keep = variances > tol * variances.max()
    whitening = directions[:, keep] / np.sqrt(variances[keep])  # P, shape (C, r)
    eigenvalues, rotation = np.linalg.eigh(whitening.T @ sigma_1 @ whitening)
    eigenvectors = whitening @ rotation  # W = P B, shape (C, r)
    ascending = np.argsort(eigenvalues)
    alternating = np.empty_like(ascending)
    alternating[0::2] = ascending[::-1][: (len(ascending) + 1) // 2]
    alternating[1::2] = ascending[: len(ascending) // 2]
    pick = alternating[:n_components]
    return eigenvectors[:, pick], eigenvalues[pick]


def log_variance_features(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Project epochs through the filters and take the normalised log-variance.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, C, T)
        Band-pass filtered epochs.
    W : ndarray, shape (C, n_components)
        Spatial filters from :func:`csp_filters`.

    Returns
    -------
    ndarray, shape (n_epochs, n_components)
        f_j = log( var(w_jᵀ X) / Σ_m var(w_mᵀ X) ).
    """
    Z = np.einsum("cm,nct->nmt", W, X)  # w_jᵀ X_i for every filter j and epoch i
    variance = Z.var(axis=2)
    return np.log(variance / variance.sum(axis=1, keepdims=True))


def csp_patterns(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Turn filters into patterns that can be interpreted as scalp maps.

    A filter says how to *combine* channels; a pattern says how a source
    *appears* on the channels: A = Σ W (Wᵀ Σ W)⁻¹ (Haufe et al. 2014), with
    Σ the average covariance of all epochs.

    Parameters
    ----------
    W : ndarray, shape (C, n_components)
        Spatial filters.
    X : ndarray, shape (n_epochs, C, T)
        Epochs used to estimate Σ.

    Returns
    -------
    ndarray, shape (C, n_components)
        Spatial patterns as columns.
    """
    sigma = class_covariance(X)
    return sigma @ W @ np.linalg.inv(W.T @ sigma @ W)
