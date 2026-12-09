"""Load EEG recordings as MNE ``Raw`` objects and check them before use.

A *recording* holds all EEG of one subject, split into *sessions* (recording
days). PhysioNet EEGMMIDB has a single session per subject; the three
motor-imagery runs are concatenated into one ``Raw`` object. BCI Competition IV
2a (BNCI2014_001, loaded through MOABB) has two sessions on different days with
six runs each.

Raw data never enters the repository. MNE downloads it into the folder from
:func:`mi_decoder.utils.data_path` (``MNE_DATA``).
"""

from __future__ import annotations

import os
import time
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mne
from mne.datasets import eegbci

from mi_decoder.config import DatasetConfig
from mi_decoder.utils import data_path, get_logger

log = get_logger("data")

#: Electrode positions. ``colin27_1005`` is the MNE 1.13 name of ``standard_1005``.
MONTAGE = "colin27_1005"
#: Name of the only session of single-day datasets.
SINGLE_SESSION = "session_0"


@dataclass
class Recording:
    """All EEG of one subject.

    Attributes
    ----------
    subject : int
        Subject ID as used by the dataset (1-based).
    sessions : dict of str to mne.io.BaseRaw
        One continuous ``Raw`` per session, in chronological order.
    """

    subject: int
    sessions: dict[str, mne.io.BaseRaw]


def _retry(func: Callable[[], object], attempts: int = 3, wait: float = 5.0) -> object:
    """Call ``func`` and retry on network errors (downloads in CI can be flaky)."""
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except OSError as exc:
            if attempt == attempts:
                raise
            log.warning("Download failed (%s), retry %d/%d", exc, attempt, attempts - 1)
            time.sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


def physionet_files(subject: int, runs: Sequence[int], path: Path | None = None) -> list[Path]:
    """Return local EDF files for one subject, downloading them if needed.

    Parameters
    ----------
    subject : int
        Subject ID between 1 and 109.
    runs : sequence of int
        Run numbers, e.g. ``(4, 8, 12)`` for imagined left vs. right fist.
    path : Path | None
        Data folder; ``None`` uses :func:`mi_decoder.utils.data_path`.

    Returns
    -------
    list of Path
        One EDF file per run.
    """
    path = data_path() if path is None else Path(path)
    files = _retry(
        lambda: eegbci.load_data(subject, list(runs), path=path, update_path=False, verbose="error")
    )
    return [Path(f) for f in files]


def load_physionet_raw(
    subject: int, runs: Sequence[int], path: Path | None = None
) -> mne.io.BaseRaw:
    """Load and concatenate runs of one PhysioNet subject.

    Channel names are standardised (``'C3..'`` becomes ``'C3'``) and the
    10-05 montage is set, so topographic plots work.

    Parameters
    ----------
    subject : int
        Subject ID between 1 and 109.
    runs : sequence of int
        Run numbers to load and concatenate.
    path : Path | None
        Data folder; ``None`` uses ``MNE_DATA``.

    Returns
    -------
    mne.io.BaseRaw
        Continuous EEG (64 channels, 160 Hz) with annotations ``T0``/``T1``/``T2``.
    """
    files = physionet_files(subject, runs, path)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose="error") for f in files]
    raw = mne.concatenate_raws(raws, verbose="error")
    eegbci.standardize(raw)
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE), verbose="error")
    return raw


def _load_physionet(dataset: DatasetConfig, subject: int, path: Path | None) -> Recording:
    raw = load_physionet_raw(subject, dataset.runs, path)
    return Recording(subject=subject, sessions={SINGLE_SESSION: raw})


def _bnci_source():
    """Return the MOABB dataset object (imported lazily: MOABB is slow to import)."""
    from moabb.datasets import BNCI2014_001

    return BNCI2014_001()


def load_runs(
    dataset: DatasetConfig, subject: int, path: Path | None = None
) -> dict[str, list[mne.io.BaseRaw]]:
    """Load every run of one subject as its own ``Raw``, grouped by session.

    Offline analyses concatenate the runs; a streaming replay plays them one
    after another, as separate recordings (pseudo-online, :mod:`mi_decoder.online`).

    Returns
    -------
    dict of str to list of mne.io.BaseRaw
        Session name → runs in recording order.
    """
    if dataset.name == "physionet":
        return {SINGLE_SESSION: [load_physionet_raw(subject, [run], path) for run in dataset.runs]}
    if dataset.name == "bnci2014_001":
        os.environ["MNE_DATA"] = str(data_path() if path is None else Path(path))
        source = _bnci_source()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # MOABB still uses "standard_1005"
            sessions = _retry(lambda: source.get_data(subjects=[subject]))[subject]
        return {
            name: [sessions[name][key] for key in sorted(sessions[name], key=int)]
            for name in dataset.sessions
        }
    raise ValueError(f"No loader for dataset {dataset.name!r}")


def _load_bnci(dataset: DatasetConfig, subject: int, path: Path | None) -> Recording:
    """Load both sessions of one BNCI2014_001 subject through MOABB.

    The stim channel marks the trial start (fixation cross); MOABB's class
    annotations sit 2 s later, at the arrow cue. Epochs are cut around the
    annotations, so t = 0 is the cue in both datasets. (Checked with decoding
    over time: chance level before the annotation, rising right after it.)
    """
    runs = load_runs(dataset, subject, path)
    raws = {name: mne.concatenate_raws(list(r), verbose="error") for name, r in runs.items()}
    return Recording(subject=subject, sessions=raws)


#: One loader per dataset; all return the same :class:`Recording` structure.
_LOADERS: dict[str, Callable[[DatasetConfig, int, Path | None], Recording]] = {
    "physionet": _load_physionet,
    "bnci2014_001": _load_bnci,
}


def load_subject(dataset: DatasetConfig, subject: int, path: Path | None = None) -> Recording:
    """Load all sessions of one subject of the configured dataset.

    Parameters
    ----------
    dataset : DatasetConfig
        Dataset section of the configuration.
    subject : int
        Subject ID (1-based).
    path : Path | None
        Data folder; ``None`` uses ``MNE_DATA``.

    Returns
    -------
    Recording
        The subject's EEG, one ``Raw`` per session.
    """
    if dataset.name not in _LOADERS:
        raise ValueError(f"No loader for dataset {dataset.name!r}")
    return _LOADERS[dataset.name](dataset, subject, path)


def check_recording(recording: Recording, dataset: DatasetConfig) -> list[str]:
    """List every reason why a recording must not be used.

    Checks the sampling rate, the number of EEG channels and whether each class
    has enough annotated trials in every session.

    Parameters
    ----------
    recording : Recording
        The loaded recording.
    dataset : DatasetConfig
        Expected properties of the dataset.

    Returns
    -------
    list of str
        Empty if the recording is fine, otherwise human-readable problems.
    """
    problems = []
    for name, raw in recording.sessions.items():
        sfreq = raw.info["sfreq"]
        if sfreq != dataset.expected_sfreq:
            problems.append(
                f"{name}: sampling rate {sfreq:g} Hz instead of {dataset.expected_sfreq:g} Hz"
            )
        n_eeg = len(mne.pick_types(raw.info, eeg=True))
        if n_eeg != dataset.n_eeg_channels:
            problems.append(f"{name}: {n_eeg} EEG channels instead of {dataset.n_eeg_channels}")
        counts = Counter(raw.annotations.description)
        for description, label in dataset.event_map.items():
            if counts[description] < dataset.min_trials_per_class:
                problems.append(
                    f"{name}: only {counts[description]} '{description}' ({label}) annotations, "
                    f"need at least {dataset.min_trials_per_class}"
                )
    return problems


def download(dataset: DatasetConfig, subjects: Sequence[int], path: Path | None = None) -> None:
    """Fetch the raw files of several subjects one after another.

    Downloading first and computing later keeps parallel workers from
    downloading the same file twice.
    """
    for subject in subjects:
        if dataset.name == "physionet":
            physionet_files(subject, dataset.runs, path)
        else:
            load_subject(dataset, subject, path)
        log.info("%s subject %d available", dataset.name, subject)
