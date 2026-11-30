from dataclasses import replace

import pytest

from mi_decoder import data
from mi_decoder.data import Recording, check_recording


def test_check_recording_accepts_valid_synthetic_data(cfg, raw_factory):
    dataset = replace(cfg.dataset("physionet"), n_eeg_channels=8)
    recording = Recording(1, {"s": raw_factory(n_trials_per_class=20)})
    assert check_recording(recording, dataset) == []


def test_check_recording_lists_every_problem(cfg, raw_factory):
    dataset = cfg.dataset("physionet")  # expects 64 channels at 160 Hz, >= 15 trials per class
    recording = Recording(88, {"s": raw_factory(sfreq=128.0, n_trials_per_class=5)})
    problems = check_recording(recording, dataset)
    assert any("sampling rate 128 Hz" in p for p in problems)
    assert any("8 EEG channels instead of 64" in p for p in problems)
    assert any("'T1' (left)" in p for p in problems)
    assert any("'T2' (right)" in p for p in problems)


def test_unknown_dataset_has_no_loader(cfg):
    dataset = replace(cfg.dataset("physionet"), name="other")
    with pytest.raises(ValueError, match="No loader"):
        data.load_subject(dataset, 1)


def test_retry_gives_up_after_the_last_attempt():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("network down")
        return "ok"

    assert data._retry(flaky, attempts=3, wait=0) == "ok"
    calls.clear()
    with pytest.raises(OSError):
        data._retry(flaky, attempts=2, wait=0)


@pytest.mark.data
def test_physionet_subject_1_loads(cfg):
    """FR-01 acceptance: 64 EEG channels, 160 Hz, T1/T2 annotations present."""
    dataset = cfg.dataset("physionet")
    recording = data.load_subject(dataset, 1)
    raw = recording.sessions[data.SINGLE_SESSION]
    assert len(raw.ch_names) == 64
    assert raw.info["sfreq"] == 160.0
    assert {"T1", "T2"} <= set(raw.annotations.description)
    assert "C3" in raw.ch_names and "C4" in raw.ch_names
    assert raw.get_montage() is not None
    assert check_recording(recording, dataset) == []
    data.download(dataset, [1])  # cached, must not fail
