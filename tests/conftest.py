"""Shared fixtures: configuration and synthetic EEG that needs no download."""

import mne
import numpy as np
import pytest

from mi_decoder.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def make_raw(
    n_channels: int = 8,
    sfreq: float = 160.0,
    n_trials_per_class: int = 10,
    labels: tuple[str, str] = ("T1", "T2"),
    trial_spacing: float = 7.0,
    seed: int = 0,
) -> mne.io.RawArray:
    """White-noise EEG with alternating annotations every ``trial_spacing`` seconds."""
    rng = np.random.default_rng(seed)
    n_trials = 2 * n_trials_per_class
    duration = 2.0 + n_trials * trial_spacing + 5.0
    data = rng.standard_normal((n_channels, int(duration * sfreq))) * 1e-5
    info = mne.create_info([f"EEG{i:02d}" for i in range(n_channels)], sfreq, "eeg")
    raw = mne.io.RawArray(data, info, verbose="error")
    onsets = 2.0 + trial_spacing * np.arange(n_trials)
    descriptions = [labels[i % 2] for i in range(n_trials)]
    raw.set_annotations(mne.Annotations(onsets, 4.0, descriptions))
    return raw


@pytest.fixture
def raw_factory():
    return make_raw


def make_mi_arrays(
    n_per_class: int = 30,
    n_channels: int = 8,
    n_times: int = 160,
    strength: float = 3.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Epochs with a built-in variance difference, like left vs. right motor imagery.

    Two hidden sources project onto the channels through fixed patterns. In
    class 0 source A is ``strength`` times stronger than source B, in class 1
    the other way round (think of ERD over the left vs. the right hemisphere).

    Returns
    -------
    X : ndarray, shape (2 * n_per_class, n_channels, n_times)
    y : ndarray, shape (2 * n_per_class,)
    patterns : ndarray, shape (n_channels, 2)
        Columns: scalp patterns of source A and source B.
    """
    rng = np.random.default_rng(seed)
    patterns = rng.standard_normal((n_channels, 2))
    patterns /= np.linalg.norm(patterns, axis=0)
    X, y = [], []
    for label in (0, 1):
        amp_a, amp_b = (strength, 1.0) if label == 0 else (1.0, strength)
        for _ in range(n_per_class):
            sources = rng.standard_normal((2, n_times)) * np.array([[amp_a], [amp_b]])
            noise = 0.5 * rng.standard_normal((n_channels, n_times))
            X.append(patterns @ sources + noise)
            y.append(label)
    X, y = np.array(X), np.array(y)
    order = rng.permutation(len(y))
    return X[order], y[order], patterns


@pytest.fixture
def mi_arrays():
    return make_mi_arrays()
