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
