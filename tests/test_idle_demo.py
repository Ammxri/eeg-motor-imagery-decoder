from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mi_decoder import demo, idle


def test_gate_needs_dwell_updates_in_a_row():
    p = np.array([0.9, 0.9, 0.2, 0.9, 0.9, 0.9, 0.9])
    assert idle.gate(p, 0.8, 3).tolist() == [False, False, False, False, False, True, True]
    assert idle.gate(p, 0.8, 1).tolist() == [True, True, False, True, True, True, True]


def test_smoothing_is_causal_and_slower():
    p = np.r_[np.zeros(10), np.ones(10)]
    s = idle.smooth(p, 0.5, 0.1)
    assert np.all(s[:10] == 0)  # nothing leaks from the future
    assert 0 < s[10] < 1 and s[-1] > 0.85
    np.testing.assert_array_equal(idle.smooth(p, 0.0, 0.1), p)


def _outputs(sfreq=10.0):
    """100 s of outputs: control only in the 4 s after each cue at 10, 30, 50, 70 s."""
    samples = np.arange(0, 1000)
    t = samples / sfreq
    control = np.zeros_like(t)
    for cue in (10, 30, 50, 70):
        control[(t >= cue + 0.5) & (t < cue + 4)] = 1.0
    p_right = np.where(((t >= 30) & (t < 35)) | ((t >= 70) & (t < 75)), 0.9, 0.1)
    return pd.DataFrame(
        {
            "sample": samples,
            "time_s": t,
            "p_control": control,
            "p_right": p_right,
            "latency_s": 0.001,
        }
    ), pd.DataFrame({"sample": [100, 300, 500, 700], "label": [0, 1, 0, 1]})


def test_score_gate_on_a_perfect_detector(cfg):
    outputs, cues = _outputs()
    c = replace(cfg, idle=replace(cfg.idle, smoothing=0.0))
    score = idle.score_gate(outputs, cues, 10.0, 0.5, 3, c)
    assert score["false_activations_per_min"] == 0
    assert score["rest_open_share"] == 0
    assert score["true_activation_rate"] == 1
    assert score["direction_accuracy"] == 1
    assert score["latency_s"] == pytest.approx(0.7)  # 0.5 s onset + 3 updates of dwell − 0.1


def test_cursor_hits_every_target_with_a_perfect_decoder(cfg):
    outputs, cues = _outputs()
    c = replace(cfg, idle=replace(cfg.idle, smoothing=0.0, default_threshold=0.5))
    frames = demo.simulate_cursor(outputs, cues, 10.0, c)
    assert (frames["outcome"] == "hit").sum() == 4
    assert (frames["outcome"] == "miss").sum() == 0
    assert frames.loc[frames["time_s"] < 10, "x"].eq(0).all()  # gate closed before the first cue


def test_video_is_rendered(cfg, tmp_path):
    outputs, cues = _outputs()
    c = replace(
        cfg,
        idle=replace(cfg.idle, smoothing=0.0, default_threshold=0.5),
        demo=replace(cfg.demo, seconds=2.0),
    )
    frames = demo.simulate_cursor(outputs, cues, 10.0, c)
    path = demo.render_video(frames, c, "test", tmp_path / "demo.mp4")
    assert path.is_file() and path.stat().st_size > 1000
    preview = demo.render_preview(path, 0.5, 1, tmp_path / "preview.gif")
    if path.suffix == ".mp4":  # ffmpeg available
        assert preview is not None and preview.stat().st_size > 1000
    else:
        assert preview is None


def test_idle_figure(cfg, tmp_path):
    from mi_decoder import plots

    outputs, cues = _outputs()
    smoothed = idle.smooth(outputs["p_control"].to_numpy(), cfg.idle.smoothing, 0.1)
    timeline = outputs.assign(
        p_control_smoothed=smoothed, gate_open=idle.gate(smoothed, 0.8, cfg.idle.dwell)
    )
    thresholds = np.round(np.arange(*cfg.idle.threshold_grid), 3)
    curve = pd.DataFrame(
        {
            "false_activations_per_min": np.linspace(8, 0.5, len(thresholds)),
            "true_activation_rate": np.linspace(1, 0.2, len(thresholds)),
        },
        index=pd.Index(thresholds, name="threshold"),
    )
    path = plots.plot_idle(
        curve, timeline, (cues["sample"] / 10.0).tolist(), cfg, tmp_path / "i.png"
    )
    assert path.is_file()


@pytest.mark.bnci
@pytest.mark.slow
def test_idle_subject_1(cfg):
    out = idle.process_subject_idle(cfg, "bnci2014_001", 1)
    assert out["detector_cv"] > 0.55  # balanced accuracy, chance 0.5
    scores = pd.DataFrame(out["scores"]).groupby("threshold").mean(numeric_only=True)
    assert scores["rest_open_share"].iloc[-1] < scores["rest_open_share"].iloc[0]
