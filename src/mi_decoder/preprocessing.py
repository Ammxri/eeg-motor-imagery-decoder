"""Re-reference, band-pass filter and cut the continuous EEG into epochs.

Notation: one epoch is a matrix X ∈ ℝ^(C × T) with C channels (rows) and T time
points (columns). A stack of epochs has shape ``(n_epochs, C, T)``.

The filter is fixed (it does not learn from the data), so applying it to the
whole recording before cross-validation does not leak information. Only
data-driven steps (CSP, scaler, classifier) must be fitted inside the folds.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import mne
import numpy as np

from mi_decoder.config import PreprocessingConfig
from mi_decoder.utils import get_logger

log = get_logger("preprocessing")

#: Integer codes of the two classes in MNE event arrays (0 is avoided on purpose).
EVENT_ID = {"left": 1, "right": 2}


def set_average_reference(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Keep only EEG channels and re-reference them to their average (in place).

    The average reference subtracts, at every time point, the mean over all
    channels. Activity common to all electrodes (e.g. from the original
    reference electrode) is removed.
    """
    raw.pick("eeg")
    raw.set_eeg_reference("average", projection=False, verbose="error")
    return raw


def bandpass_filter(raw: mne.io.BaseRaw, pre: PreprocessingConfig) -> mne.io.BaseRaw:
    """Apply a zero-phase FIR band-pass filter (in place).

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG.
    pre : PreprocessingConfig
        Cut-off frequencies and filter design.

    Returns
    -------
    mne.io.BaseRaw
        The filtered recording (same object).
    """
    raw.filter(
        pre.l_freq,
        pre.h_freq,
        method="fir",
        phase="zero",
        fir_design=pre.fir_design,
        skip_by_annotation=pre.skip_by_annotation,
        verbose="error",
    )
    return raw


def filter_coefficients(sfreq: float, pre: PreprocessingConfig) -> np.ndarray:
    """Return the FIR coefficients that :func:`bandpass_filter` uses."""
    return mne.filter.create_filter(
        None, sfreq, pre.l_freq, pre.h_freq, fir_design=pre.fir_design, verbose="error"
    )


def filter_summary(sfreq: float, pre: PreprocessingConfig) -> list[str]:
    """Describe the band-pass filter in MNE's own words (length, transition bands).

    Parameters
    ----------
    sfreq : float
        Sampling rate in Hz.
    pre : PreprocessingConfig
        Filter settings.

    Returns
    -------
    list of str
        One line per filter property, as logged by MNE.
    """
    with mne.utils.catch_logging() as captured:
        mne.filter.create_filter(
            None, sfreq, pre.l_freq, pre.h_freq, fir_design=pre.fir_design, verbose=True
        )
    lines = [line.strip("- ").strip() for line in captured.getvalue().splitlines()]
    return [line for line in lines if line]


def make_epochs(
    raw: mne.io.BaseRaw, event_map: dict[str, str], window: tuple[float, float]
) -> mne.Epochs:
    """Cut epochs around the cues of both classes.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Pre-processed continuous EEG with annotations.
    event_map : dict of str to str
        Annotation description to class label, e.g. ``{"T1": "left", "T2": "right"}``.
    window : tuple of float
        Start and end in seconds relative to the cue, e.g. ``(-1.0, 4.0)``.

    Returns
    -------
    mne.Epochs
        Epochs labelled ``left`` and ``right``; no baseline correction.
    """
    annotation_ids = {desc: EVENT_ID[label] for desc, label in event_map.items()}
    events, _ = mne.events_from_annotations(raw, event_id=annotation_ids, verbose="error")
    epochs = mne.Epochs(
        raw,
        events,
        event_id=EVENT_ID,
        tmin=window[0],
        tmax=window[1],
        baseline=None,
        picks="eeg",
        preload=True,
        verbose="error",
    )
    _log_drops(epochs, n_events=len(events))
    return epochs


def _log_drops(epochs: mne.Epochs, n_events: int) -> None:
    """Report every dropped trial with its reason, so nothing is lost silently."""
    reasons = Counter(reason for entry in epochs.drop_log for reason in entry)
    counts = epoch_counts(epochs)
    log.info(
        "%d of %d trials kept (left %d, right %d)", len(epochs), n_events, counts.left, counts.right
    )
    if reasons:
        log.warning("Dropped trials by reason: %s", dict(reasons))


@dataclass(frozen=True)
class TrialCounts:
    """Number of kept trials per class and of dropped trials."""

    left: int
    right: int
    dropped: int


def epoch_counts(epochs: mne.Epochs) -> TrialCounts:
    """Count kept trials per class and dropped trials."""
    codes = epochs.events[:, 2]
    dropped = sum(1 for entry in epochs.drop_log if entry)
    return TrialCounts(
        left=int(np.sum(codes == EVENT_ID["left"])),
        right=int(np.sum(codes == EVENT_ID["right"])),
        dropped=dropped,
    )


def epochs_to_arrays(
    epochs: mne.Epochs, window: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Crop epochs to the classification window and return data and labels.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochs from :func:`make_epochs`.
    window : tuple of float
        Classification window in seconds after the cue, e.g. ``(1.0, 2.0)``.

    Returns
    -------
    X : ndarray, shape (n_epochs, C, T)
        EEG in volts.
    y : ndarray, shape (n_epochs,)
        0 for ``left``, 1 for ``right``.
    """
    cropped = epochs.copy().crop(tmin=window[0], tmax=window[1])
    X = cropped.get_data(copy=True)
    y = (cropped.events[:, 2] == EVENT_ID["right"]).astype(int)
    return X, y


def preprocess(
    raw: mne.io.BaseRaw,
    pre: PreprocessingConfig,
    event_map: dict[str, str],
    *,
    bandpass: bool = True,
) -> mne.Epochs:
    """Run the full pre-processing chain on a copy of ``raw``.

    Average reference → zero-phase FIR band-pass (optional) → epochs in the
    display window (e.g. −1 to 4 s around the cue).

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG as returned by :func:`mi_decoder.data.load_subject`.
    pre : PreprocessingConfig
        Reference, filter and window settings.
    event_map : dict of str to str
        Annotation description to class label.
    bandpass : bool
        ``False`` keeps the broadband signal, e.g. for spectra and
        time-frequency plots.

    Returns
    -------
    mne.Epochs
        Labelled epochs, the input ``raw`` is left unchanged.
    """
    raw = set_average_reference(raw.copy())
    if bandpass:
        bandpass_filter(raw, pre)
    return make_epochs(raw, event_map, pre.display_window)
