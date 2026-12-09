"""Closed-loop demo: the decoded signal moves a ball on the screen, rendered as a short video.

A recorded run of the test day is streamed through the gated decoders of
:mod:`mi_decoder.idle` (rest-vs-control gate + left/right decoder), at the
real update rate. Every update the ball moves towards the decoded side while
the gate is open and stays put while it is closed. At each cue the ball returns
to the centre and the target on the cued side lights up.

What this shows and what it does not: decoding, gating and the screen update
run as an online system would run them (causal filter, sliding window, the
latency measured in the pseudo-online analysis). The EEG, however, is a
recording: the participant never saw this ball, so the person cannot react to
the feedback. A closed loop *with* a person needs a live amplifier with
electrodes over the motor cortex (C3/C4); consumer headbands without these
channels cannot decode hand motor imagery.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402

from mi_decoder.config import Config  # noqa: E402
from mi_decoder.data import load_runs  # noqa: E402
from mi_decoder.idle import calibrate_gated, gate, smooth  # noqa: E402
from mi_decoder.online import _cues  # noqa: E402
from mi_decoder.utils import get_logger, set_seeds, setup_logging, write_json  # noqa: E402

log = get_logger("demo")


def simulate_cursor(
    outputs: pd.DataFrame, cues: pd.DataFrame, sfreq: float, cfg: Config
) -> pd.DataFrame:
    """Move the ball with the gated decoder output, one update at a time.

    Parameters
    ----------
    outputs : DataFrame
        From :meth:`mi_decoder.idle.GatedDecoders.replay`.
    cues : DataFrame
        Cue sample and label of every trial of the run.
    sfreq : float
        Sampling rate of the run.
    cfg : Config
        ``online.step``, ``idle`` gate settings and ``demo`` dynamics.

    Returns
    -------
    DataFrame
        Per update: ``time_s, p_control, open, p_right, x, target, outcome``;
        ``target`` is ``left``/``right`` during the imagery period of a trial,
        ``outcome`` marks the update where a trial is hit, missed or ends empty.
    """
    step = cfg.online.step
    p_control = smooth(outputs["p_control"].to_numpy(), cfg.idle.smoothing, step)
    is_open = gate(p_control, cfg.idle.default_threshold, cfg.idle.dwell)
    times = outputs["time_s"].to_numpy()
    cue_times = cues["sample"].to_numpy() / sfreq
    x, target, trial_done, target_until = 0.0, None, True, -np.inf
    rows = []
    for i, t in enumerate(times):
        started = np.flatnonzero((cue_times <= t) & (cue_times > t - step))
        outcome = ""
        if len(started):  # a new trial: ball back to the centre, target on the cued side
            label = cues["label"].iloc[started[0]]
            target, x, trial_done = ("right" if label else "left"), 0.0, False
            target_until = cue_times[started[0]] + cfg.idle.control_span[1]
        elif target is not None and t > target_until:
            if not trial_done:
                outcome = "timeout"
            target, trial_done = None, True
        if is_open[i]:
            x = float(
                np.clip(x + cfg.demo.speed * (2 * outputs["p_right"].iloc[i] - 1) * step, -1, 1)
            )
        if target is not None and not trial_done and abs(x) >= cfg.demo.hit_level:
            outcome = "hit" if (x > 0) == (target == "right") else "miss"
            trial_done = True
        rows.append(
            (t, p_control[i], bool(is_open[i]), outputs["p_right"].iloc[i], x, target, outcome)
        )
    return pd.DataFrame(
        rows, columns=["time_s", "p_control", "open", "p_right", "x", "target", "outcome"]
    )


def render_video(frames: pd.DataFrame, cfg: Config, title: str, path: Path) -> Path:
    """Draw every update as one video frame (MP4 via ffmpeg, GIF if ffmpeg is missing)."""
    frames = frames[frames["time_s"] <= frames["time_s"].iloc[0] + cfg.demo.seconds].reset_index(
        drop=True
    )
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100)
    track = fig.add_axes([0.05, 0.52, 0.9, 0.32])
    trace = fig.add_axes([0.08, 0.12, 0.88, 0.28])
    fig.text(0.5, 0.95, title, ha="center", fontsize=11, weight="bold")
    fig.text(
        0.5,
        0.015,
        "Replay of recorded EEG through the online pipeline. The participant did not see this "
        "feedback.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    track.set(xlim=(-1.15, 1.15), ylim=(-0.6, 0.6), xticks=[], yticks=[])
    for side in (-1, 1):
        track.add_patch(plt.Rectangle((side * 0.85 - 0.12, -0.35), 0.24, 0.7, fill=False, lw=2))
    left_box = track.add_patch(plt.Rectangle((-0.97, -0.35), 0.24, 0.7, alpha=0.0, color="#1f77b4"))
    right_box = track.add_patch(plt.Rectangle((0.73, -0.35), 0.24, 0.7, alpha=0.0, color="#d62728"))
    track.axvline(0, color="#cccccc", lw=1)
    (ball,) = track.plot([0], [0], "o", ms=26, color="k")
    status = track.text(0, 0.47, "", ha="center", fontsize=12, weight="bold")
    score = track.text(1.12, -0.55, "", ha="right", fontsize=9)
    cue_text = track.text(0, -0.52, "", ha="center", fontsize=10)
    window = 10.0
    (line_control,) = trace.plot([], [], color="#2ca02c", lw=1.2, label="P(control), smoothed")
    (line_right,) = trace.plot([], [], color="#1f77b4", lw=1.0, label="P(right)")
    trace.axhline(cfg.idle.default_threshold, color="#2ca02c", ls=":", lw=0.8)
    trace.set(ylim=(0, 1), xlabel="Time (s)", ylabel="Probability")
    trace.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
    hits = misses = 0

    def draw(i: int):
        nonlocal hits, misses
        row = frames.iloc[i]
        hits += row["outcome"] == "hit"
        misses += row["outcome"] == "miss"
        ball.set_data([row["x"]], [0])
        ball.set_color("#2ca02c" if row["open"] else "#888888")
        status.set_text("CONTROL" if row["open"] else "REST")
        status.set_color("#2ca02c" if row["open"] else "#888888")
        left_box.set_alpha(0.35 if row["target"] == "left" else 0.0)
        right_box.set_alpha(0.35 if row["target"] == "right" else 0.0)
        cue_text.set_text(
            {"left": "cue: imagine LEFT hand", "right": "cue: imagine RIGHT hand"}.get(
                row["target"], ""
            )
        )
        score.set_text(f"hits {hits}  misses {misses}")
        visible = frames[(frames["time_s"] > row["time_s"] - window) & (frames.index <= i)]
        line_control.set_data(visible["time_s"], visible["p_control"])
        line_right.set_data(visible["time_s"], visible["p_right"])
        trace.set_xlim(row["time_s"] - window, row["time_s"])
        return ball, status, left_box, right_box, cue_text, score, line_control, line_right

    movie = animation.FuncAnimation(fig, draw, frames=len(frames), blit=False)
    fps = int(round(1 / cfg.online.step))
    path.parent.mkdir(parents=True, exist_ok=True)
    if animation.writers.is_available("ffmpeg"):
        # 500 kbit/s keeps a 60 s video under 4 MB (no file over 5 MB in the repository)
        movie.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=500))
    else:
        path = path.with_suffix(".gif")
        movie.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return path


def render_preview(video: Path, start_s: float, seconds: float, path: Path) -> Path | None:
    """Short GIF cut from the video for the README (GitHub does not play repository MP4s inline).

    Returns ``None`` without ffmpeg or when the video is already a GIF.
    """
    ffmpeg = shutil.which(plt.rcParams["animation.ffmpeg_path"])
    if ffmpeg is None or video.suffix != ".mp4":
        return None
    graph = (
        "fps=10,scale=640:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    )
    command = [ffmpeg, "-loglevel", "error", "-y", "-ss", f"{start_s:.2f}", "-t", f"{seconds:g}"]
    subprocess.run([*command, "-i", str(video), "-vf", graph, str(path)], check=True)
    return path


def run_demo(
    cfg: Config, *, realtime: bool = False, output_dir: Path | None = None
) -> dict[str, Any]:
    """Calibrate on day 1, replay one run of day 2, move the ball, write video and summary."""
    setup_logging()
    mne.set_log_level("WARNING")
    set_seeds(cfg.seed)
    dataset = cfg.dataset(cfg.online.dataset)
    out = output_dir or cfg.results_dir / "demo"
    sessions = load_runs(dataset, cfg.demo.subject)
    decoders = calibrate_gated(cfg, dataset, sessions[dataset.sessions[0]])
    raw = sessions[dataset.sessions[1]][cfg.demo.run]
    outputs = decoders.replay(raw, cfg, realtime=realtime)
    frames = simulate_cursor(outputs, _cues(raw, dataset.event_map), decoders.sfreq, cfg)
    title = (
        f"Motor-imagery BCI demo: BCI Competition IV 2a, subject {cfg.demo.subject}, "
        f"day 2, run {cfg.demo.run + 1}"
    )
    video = render_video(frames, cfg, title, out / "closed_loop_demo.mp4")
    shown = frames[frames["time_s"] <= frames["time_s"].iloc[0] + cfg.demo.seconds]
    # preview: 15 s of the video, starting one second before the first cue
    first_cue = shown.loc[shown["target"].notna(), "time_s"]
    start = (
        max(0.0, float(first_cue.iloc[0] - frames["time_s"].iloc[0]) - 1) if len(first_cue) else 0
    )
    preview = render_preview(video, start, 15, out / "closed_loop_demo_preview.gif")
    summary = {
        "subject": cfg.demo.subject,
        "run": cfg.demo.run,
        "video": video.name,
        "preview": preview.name if preview else None,
        "seconds_shown": cfg.demo.seconds,
        "whole_run": {k: int((frames["outcome"] == k).sum()) for k in ("hit", "miss", "timeout")},
        "shown": {k: int((shown["outcome"] == k).sum()) for k in ("hit", "miss", "timeout")},
        "latency_ms_median": float(outputs["latency_s"].median() * 1000),
        "detector_cv": decoders.detector_cv,
        "note": "replayed recording; the participant did not see the feedback",
    }
    write_json(out / "demo_summary.json", summary)
    frames.to_csv(out / "demo_frames.csv", index=False, float_format="%.4f")
    log.info("Demo video written to %s", video)
    return summary
