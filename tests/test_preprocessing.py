import logging

import mne
import numpy as np
import pytest

from mi_decoder import preprocessing as pp
from mi_decoder.data import SINGLE_SESSION, load_subject

EVENT_MAP = {"T1": "left", "T2": "right"}


def test_average_reference_removes_the_common_signal(raw_factory):
    raw = raw_factory()
    raw.add_channels(
        [mne.io.RawArray(np.zeros((1, raw.n_times)), mne.create_info(["EOG"], 160.0, "eog"))],
        force_update_info=True,
    )
    raw._data[:8] += 5e-5  # identical offset on every EEG channel
    pp.set_average_reference(raw)
    assert "EOG" not in raw.ch_names
    np.testing.assert_allclose(raw.get_data().mean(axis=0), 0.0, atol=1e-12)


def test_bandpass_keeps_mu_and_removes_slow_and_fast_activity(cfg):
    sfreq = 160.0
    t = np.arange(0, 30, 1 / sfreq)
    signal = np.sin(2 * np.pi * 2 * t) + np.sin(2 * np.pi * 12 * t) + np.sin(2 * np.pi * 50 * t)
    raw = mne.io.RawArray(signal[np.newaxis] * 1e-5, mne.create_info(["Cz"], sfreq, "eeg"))
    pp.bandpass_filter(raw, cfg.preprocessing)
    spectrum = np.abs(np.fft.rfft(raw.get_data()[0, 800:-800]))
    freqs = np.fft.rfftfreq(len(t) - 1600, 1 / sfreq)

    def amp(f):
        return spectrum[np.argmin(np.abs(freqs - f))]

    assert amp(12) > 100 * amp(2)
    assert amp(12) > 100 * amp(50)


def test_filter_is_linear_phase_and_described(cfg):
    h = pp.filter_coefficients(160.0, cfg.preprocessing)
    assert len(h) % 2 == 1
    np.testing.assert_allclose(h, h[::-1])  # symmetric → zero phase after forward use
    summary = " ".join(pp.filter_summary(160.0, cfg.preprocessing))
    assert "Filter length" in summary
    assert "transition bandwidth" in summary


def test_epochs_have_labels_shapes_and_counts(cfg, raw_factory):
    raw = raw_factory(n_trials_per_class=10)
    epochs = pp.preprocess(raw, cfg.preprocessing, EVENT_MAP)
    counts = pp.epoch_counts(epochs)
    assert (counts.left, counts.right, counts.dropped) == (10, 10, 0)
    assert epochs.get_data().shape == (20, 8, 801)  # −1 … 4 s at 160 Hz
    X, y = pp.epochs_to_arrays(epochs, (1.0, 2.0))
    assert X.shape == (20, 8, 161)
    assert y.tolist() == [0, 1] * 10
    assert len(raw.ch_names) == 8 and raw.get_data().mean() != 0  # input untouched


def test_dropped_trials_are_reported(cfg, raw_factory, caplog):
    raw = raw_factory(n_trials_per_class=10)
    # a cue 1 s before the end: its epoch (−1 … 4 s) does not fit and is dropped
    raw.annotations.append(raw.times[-1] - 1.0, 4.0, "T1")
    caplog.set_level(logging.INFO, logger="mi_decoder")
    epochs = pp.preprocess(raw, cfg.preprocessing, EVENT_MAP, bandpass=False)
    assert len(epochs) == 20
    assert "20 of 21 trials kept" in caplog.text


@pytest.mark.data
def test_subject_1_epochs(cfg):
    dataset = cfg.dataset("physionet")
    raw = load_subject(dataset, 1).sessions[SINGLE_SESSION]
    epochs = pp.preprocess(raw, cfg.preprocessing, dataset.event_map)
    counts = pp.epoch_counts(epochs)
    assert counts.left + counts.right == 45
    assert counts.dropped == 0
    X, y = pp.epochs_to_arrays(epochs, dataset.classification_window)
    assert X.shape == (45, 64, 161)
    assert set(np.unique(y)) == {0, 1}
