"""Reproduce the official MNE CSP example as a plausibility check (FR-02, Gate 1).

The MNE example "Motor imagery decoding from EEG data using the Common Spatial
Pattern (CSP)" reports a mean accuracy of about 0.92 for subject 1, runs 6, 10
and 14 (imagined hands vs. feet). If this environment cannot reproduce that
number within the tolerance, something in the installation or the data is
wrong and all later results would be suspect.

The steps below follow the example line by line on purpose; they do not reuse
the project's own pre-processing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import mne
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import ShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline

from mi_decoder.config import ReferenceConfig
from mi_decoder.data import load_physionet_raw
from mi_decoder.features import make_csp
from mi_decoder.utils import get_logger

log = get_logger("reference")


@dataclass(frozen=True)
class ReferenceResult:
    """Outcome of the reference reproduction."""

    accuracy: float
    accuracy_std: float
    chance_level: float
    expected_accuracy: float
    tolerance: float
    deviation: float
    passed: bool
    n_epochs: int

    def to_dict(self) -> dict[str, float | bool | int]:
        """Return a JSON-friendly dictionary."""
        return asdict(self)


def run_reference_check(cfg: ReferenceConfig, path: Path | None = None) -> ReferenceResult:
    """Run the official MNE CSP example and compare with its documented accuracy.

    Parameters
    ----------
    cfg : ReferenceConfig
        Subject, runs, filter, CSP and cross-validation settings of the example.
    path : Path | None
        Data folder; ``None`` uses ``MNE_DATA``.

    Returns
    -------
    ReferenceResult
        Mean accuracy, deviation from the documented value and the verdict.
    """
    raw = load_physionet_raw(cfg.subject, cfg.runs, path)
    raw.annotations.rename(dict(T1="hands", T2="feet"))
    raw.set_eeg_reference(projection=True, verbose="error")
    raw.filter(
        cfg.l_freq, cfg.h_freq, fir_design="firwin", skip_by_annotation="edge", verbose="error"
    )
    picks = mne.pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False, exclude="bads")
    epochs = mne.Epochs(
        raw,
        event_id=["hands", "feet"],
        tmin=-1.0,
        tmax=4.0,
        proj=True,
        picks=picks,
        baseline=None,
        preload=True,
        verbose="error",
    )
    epochs_train = epochs.copy().crop(tmin=1.0, tmax=2.0)
    labels = epochs.events[:, -1] - 2

    cv = ShuffleSplit(cfg.n_splits, test_size=cfg.test_size, random_state=cfg.random_state)
    clf = Pipeline(
        [("CSP", make_csp(cfg.n_components, reg=None)), ("LDA", LinearDiscriminantAnalysis())]
    )
    with mne.utils.use_log_level("warning"):  # CSP logs every covariance estimate otherwise
        scores = cross_val_score(clf, epochs_train.get_data(copy=False), labels, cv=cv)

    class_balance = float(np.mean(labels == labels[0]))
    accuracy = float(np.mean(scores))
    deviation = abs(accuracy - cfg.expected_accuracy)
    result = ReferenceResult(
        accuracy=round(accuracy, 4),
        accuracy_std=round(float(np.std(scores)), 4),
        chance_level=round(max(class_balance, 1.0 - class_balance), 4),
        expected_accuracy=cfg.expected_accuracy,
        tolerance=cfg.tolerance,
        deviation=round(deviation, 4),
        passed=deviation <= cfg.tolerance,
        n_epochs=len(epochs),
    )
    log.info(
        "Reference check: accuracy %.3f (expected %.3f ± %.2f) → %s",
        result.accuracy,
        cfg.expected_accuracy,
        cfg.tolerance,
        "passed" if result.passed else "FAILED",
    )
    return result
