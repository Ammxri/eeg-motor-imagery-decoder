import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from mi_decoder import online


class WindowMean(BaseEstimator):
    """Fake classifier: 'P(right)' = mean of the first channel of the window (no fitting)."""

    def predict_proba(self, X):
        p = X[:, 0, :].mean(axis=1)
        return np.column_stack([1 - p, p])


@pytest.fixture
def stream():
    rng = np.random.default_rng(0)
    return rng.standard_normal((4, 2000))


def _decoder(window=50, step=10):
    sos = online.causal_bandpass(250.0, 8.0, 30.0, 4)
    return online.StreamingDecoder(WindowMean(), sos, 4, window=window, step=step)


def _replay(decoder, data, chunk):
    decoder.reset()
    out = []
    for begin in range(0, data.shape[1], chunk):
        out.extend(decoder.push(data[:, begin : begin + chunk]))
    return np.array([(i, p) for i, p, _ in out])


def test_causal_filter_ignores_the_future(stream):
    sos = online.causal_bandpass(250.0, 8.0, 30.0, 4)
    changed = stream.copy()
    changed[:, 1000:] = 0.0
    a = online._filtered_run_array(stream, sos)
    b = online._filtered_run_array(changed, sos)
    np.testing.assert_allclose(a[:, :1000], b[:, :1000])
    assert not np.allclose(a[:, 1000:], b[:, 1000:])


@pytest.mark.parametrize("chunk", [1, 7, 10, 64])
def test_outputs_do_not_depend_on_packet_size(stream, chunk):
    reference = _replay(_decoder(), stream, 10)
    np.testing.assert_allclose(_replay(_decoder(), stream, chunk), reference)


def test_stream_windows_match_the_offline_causal_signal(stream):
    sos = online.causal_bandpass(250.0, 8.0, 30.0, 4)
    outputs = _replay(_decoder(window=50, step=10), stream, 13)
    filtered = online._filtered_run_array(stream, sos)
    assert outputs[0, 0] == 49  # first output once the window is full
    assert np.all(np.diff(outputs[:, 0]) == 10)  # then exactly every step
    for sample, p in outputs[:5]:
        end = int(sample) + 1
        assert p == pytest.approx(filtered[0, end - 50 : end].mean())


def test_latency_is_measured_per_packet(stream):
    decoder = _decoder()
    out = decoder.push(stream[:, :60])
    assert len(out) == 2  # window full at sample 49, next output at 59
    assert out[0][2] == out[1][2] > 0


def test_group_delay_is_positive_and_plausible():
    sos = online.causal_bandpass(250.0, 8.0, 30.0, 4)
    assert 10 < online.group_delay_ms(sos, 250.0, 12.0) < 200


def test_score_run_counts_correct_outputs():
    sfreq = 10.0
    samples = np.arange(0, 200)
    p = np.where((samples >= 50) & (samples < 100), 0.9, 0.2)  # "right" after cue 1, else "left"
    outputs = pd.DataFrame({"sample": samples, "p_right": p, "latency_s": 0.001})
    cues = pd.DataFrame({"sample": [50, 150], "label": [1, 0]})
    cfg = type("C", (), {"online": type("O", (), {"step": 0.1, "decision_window": (1.0, 4.0)})})
    over, trials, rest = online.score_run(outputs, cues, sfreq, cfg)
    assert trials["correct"].tolist() == [1, 1]
    assert over.loc[(over.trial == 0) & (over.time == 1.0), "correct"].item() == 1
    assert rest["rest_bias"] == pytest.approx(-0.3)


@pytest.mark.bnci
@pytest.mark.slow
def test_online_subject_1(cfg):
    out = online.process_subject_online(cfg, "bnci2014_001", 1)
    assert out["excluded"] is None
    assert len(out["per_run"]) == 6
    assert out["calibration_cv"] > 0.7
    assert np.median(out["latency_ms"]) < cfg.online.step * 1000
