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


def test_bnci_loader_with_a_fake_moabb(cfg, raw_factory, monkeypatch, tmp_path):
    labels = ("left_hand", "right_hand")

    class FakeBNCI:
        def get_data(self, subjects):
            def session(seed):
                return {
                    str(run): raw_factory(
                        n_channels=22, sfreq=250.0, labels=labels, seed=seed + run
                    )
                    for run in (1, 0)
                }  # unordered on purpose

            return {subjects[0]: {"0train": session(0), "1test": session(10)}}

    monkeypatch.setattr(data, "_bnci_source", FakeBNCI)
    dataset = cfg.dataset("bnci2014_001")
    recording = data.load_subject(dataset, 3, path=tmp_path)
    assert list(recording.sessions) == ["0train", "1test"]
    raw = recording.sessions["0train"]
    first_cue = raw.annotations.onset[raw.annotations.description == "left_hand"][0]
    assert first_cue == pytest.approx(2.0)  # annotations stay where MOABB put them (the cue)
    assert (raw.annotations.description == "left_hand").sum() == 20  # 10 per run, two runs
    assert data.os.environ["MNE_DATA"] == str(tmp_path)
    problems = check_recording(recording, dataset)
    assert problems and all("annotations" in p for p in problems)  # 20 < 50 trials per class


@pytest.mark.bnci
def test_bnci_subject_1_loads(cfg):
    dataset = cfg.dataset("bnci2014_001")
    recording = data.load_subject(dataset, 1)
    assert list(recording.sessions) == ["0train", "1test"]
    for raw in recording.sessions.values():
        assert raw.info["sfreq"] == 250.0
        assert (raw.annotations.description == "left_hand").sum() == 72
    assert check_recording(recording, dataset) == []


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
