"""Idle detection: recognise when the user does NOT want to control anything.

The pseudo-online replay (:mod:`mi_decoder.online`) shows the problem: at rest
the left/right decoder does not output 0.5, it leans to one side. A BCI that
always outputs left or right moves the cursor although nobody wants it to.

Here a second decoder, trained on **rest vs. control** (any motor imagery),
gates the left/right decoder. A command is only issued when

* P(control) > ``threshold`` for at least ``dwell`` consecutive updates, and
* then the direction is the left/right decoder's output.

Both decoders see the same causally filtered stream. On the replayed second day
the evaluation counts

* **false activations per minute of rest** (gate opens in the fixation period
  before a cue or in the break after the imagery),
* **true activation rate** (gate open at least once while the user imagines,
  0.5–4 s after the cue) and the share of correct directions while open,
* **detection latency** (cue → first opening),

for a range of thresholds (an operating curve) and for one default threshold.
Rest data come from the fixation cross before each cue and the break after it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.model_selection import GroupKFold, cross_val_score

from mi_decoder import plots
from mi_decoder.config import Config, DatasetConfig
from mi_decoder.data import check_recording, load_runs, load_subject
from mi_decoder.models import make_lda_pipeline
from mi_decoder.online import (
    StreamingDecoder,
    _cues,
    _filtered_run,
    calibration_windows,
    causal_bandpass,
    replay_run,
)
from mi_decoder.utils import get_logger, run_metadata, set_seeds, setup_logging, timer, write_json

log = get_logger("idle")


def rest_windows(
    runs: list[mne.io.BaseRaw], cfg: Config, dataset: DatasetConfig, sos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Windows from the calibration day in which the user does not imagine anything.

    Windows of ``online.window`` seconds end at the times in ``idle.rest_window_ends``
    (seconds relative to the cue): before the cue the fixation cross is shown,
    after the imagery period comes the break.

    Returns
    -------
    X : ndarray, shape (n_windows, C, W)
    trial : ndarray, shape (n_windows,)
        Trial number, for grouped cross-validation.
    """
    sfreq = runs[0].info["sfreq"]
    width = int(round(cfg.online.window * sfreq))
    X, trial = [], []
    n_trial = 0
    for raw in runs:
        data = _filtered_run(raw, sos)
        for cue in _cues(raw, dataset.event_map).itertuples():
            for end in cfg.idle.rest_window_ends:
                stop = cue.sample + int(round(end * sfreq))
                if stop - width >= 0 and stop <= data.shape[1]:
                    X.append(data[:, stop - width : stop])
                    trial.append(n_trial)
            n_trial += 1
    return np.array(X), np.array(trial)


def smooth(p: np.ndarray, time_constant: float, step: float) -> np.ndarray:
    """Exponential moving average with ``time_constant`` seconds (0 = no smoothing).

    Uses only past outputs, so it stays causal; it trades reaction time for
    fewer spurious openings.
    """
    if time_constant <= 0:
        return p
    alpha = 1.0 - np.exp(-step / time_constant)
    out = np.empty_like(p)
    level = p[0]
    for i, value in enumerate(p):
        level += alpha * (value - level)
        out[i] = level
    return out


def gate(p_control: np.ndarray, threshold: float, dwell: int) -> np.ndarray:
    """Open the gate where P(control) has exceeded ``threshold`` for ``dwell`` updates in a row.

    Parameters
    ----------
    p_control : ndarray, shape (n_outputs,)
        Output of the rest-vs-control decoder at every update.
    threshold : float
        Probability the detector must exceed.
    dwell : int
        Consecutive updates above the threshold before a command is allowed.

    Returns
    -------
    ndarray of bool
        ``True`` where commands may be issued.
    """
    above = p_control > threshold
    run_length = np.zeros(len(above), dtype=int)
    count = 0
    for i, flag in enumerate(above):
        count = count + 1 if flag else 0
        run_length[i] = count
    return run_length >= dwell


def score_gate(
    outputs: pd.DataFrame,
    cues: pd.DataFrame,
    sfreq: float,
    threshold: float,
    dwell: int,
    cfg: Config,
) -> dict[str, float]:
    """Score the gate: false activations at rest, activations during imagery, latency."""
    times = outputs["sample"].to_numpy() / sfreq
    p_control = smooth(outputs["p_control"].to_numpy(), cfg.idle.smoothing, cfg.online.step)
    is_open = gate(p_control, threshold, dwell)
    onsets = np.flatnonzero(is_open & ~np.r_[False, is_open[:-1]])  # gate opening events
    step = cfg.online.step
    rest_time, false_activations, rest_open = 0.0, 0, 0
    hits, latencies, correct, open_outputs = 0, [], 0, 0
    control_start, control_stop = cfg.idle.control_span
    for cue in cues.itertuples():
        t_cue = cue.sample / sfreq
        for start, stop in cfg.idle.rest_spans:
            in_span = (times >= t_cue + start) & (times < t_cue + stop)
            rest_time += in_span.sum() * step
            false_activations += int(np.isin(onsets, np.flatnonzero(in_span)).sum())
            rest_open += int((in_span & is_open).sum())
        in_control = (times >= t_cue + control_start) & (times < t_cue + control_stop)
        opened = np.flatnonzero(in_control & is_open)
        if len(opened):
            hits += 1
            latencies.append(times[opened[0]] - t_cue)
            direction = outputs["p_right"].to_numpy()[opened] > 0.5
            correct += int(np.sum(direction == bool(cue.label)))
            open_outputs += len(opened)
    minutes = rest_time / 60
    return {
        "threshold": threshold,
        "false_activations_per_min": false_activations / minutes if minutes else np.nan,
        "rest_open_share": rest_open * step / rest_time if rest_time else np.nan,
        "true_activation_rate": hits / len(cues) if len(cues) else np.nan,
        "latency_s": float(np.median(latencies)) if latencies else np.nan,
        "direction_accuracy": correct / open_outputs if open_outputs else np.nan,
        "rest_minutes": minutes,
    }


@dataclass
class GatedDecoders:
    """Rest-vs-control detector and left/right decoder, calibrated on day 1."""

    detector: BaseEstimator
    direction: BaseEstimator
    sos: np.ndarray
    sfreq: float
    n_channels: int
    detector_cv: float

    def replay(self, raw: mne.io.BaseRaw, cfg: Config, realtime: bool = False) -> pd.DataFrame:
        """Stream one run through both decoders.

        Returns columns ``sample, time_s, p_control, p_right, latency_s``.
        """
        width = int(round(cfg.online.window * self.sfreq))
        step = int(round(cfg.online.step * self.sfreq))
        chunk = int(round(cfg.online.chunk * self.sfreq))
        det = replay_run(
            StreamingDecoder(self.detector, self.sos, self.n_channels, width, step), raw, chunk
        )
        lr = replay_run(
            StreamingDecoder(self.direction, self.sos, self.n_channels, width, step),
            raw,
            chunk,
            realtime=realtime,
        )
        return pd.DataFrame(
            {
                "sample": det["sample"],
                "time_s": det["sample"] / self.sfreq,
                "p_control": det["p_right"],  # column 1 of the detector = P(control)
                "p_right": lr["p_right"],
                "latency_s": det["latency_s"] + lr["latency_s"],
            }
        )


def calibrate_gated(
    cfg: Config, dataset: DatasetConfig, calibration: list[mne.io.BaseRaw]
) -> GatedDecoders:
    """Fit the rest-vs-control detector and the left/right decoder on the calibration runs."""
    sfreq = calibration[0].info["sfreq"]
    sos = causal_bandpass(
        sfreq, cfg.preprocessing.l_freq, cfg.preprocessing.h_freq, cfg.online.filter_order
    )
    X_control, y_direction, trial_control = calibration_windows(calibration, cfg, dataset, sos)
    X_rest, trial_rest = rest_windows(calibration, cfg, dataset, sos)
    X = np.concatenate([X_rest, X_control])
    y = np.r_[np.zeros(len(X_rest), int), np.ones(len(X_control), int)]
    groups = np.r_[trial_rest, trial_control]
    rank = X.shape[1] - 1
    detector = make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg, rank)
    direction = make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg, rank)
    with mne.utils.use_log_level("warning"):
        # balanced accuracy: there are about three control windows per rest window, so plain
        # accuracy would reward always answering "control" (chance stays 0.5 this way)
        detector_cv = cross_val_score(
            detector, X, y, groups=groups, cv=GroupKFold(5), scoring="balanced_accuracy"
        ).mean()
        detector.fit(X, y)
        direction.fit(X_control, y_direction)
    return GatedDecoders(detector, direction, sos, sfreq, X.shape[1], float(detector_cv))


def process_subject_idle(cfg: Config, dataset_name: str, subject: int) -> dict[str, Any]:
    """Calibrate both decoders on day 1, replay day 2 and score the gate for all thresholds."""
    setup_logging()
    mne.set_log_level("WARNING")
    set_seeds(cfg.seed)
    dataset = cfg.dataset(dataset_name)
    problems = check_recording(load_subject(dataset, subject), dataset)
    if problems:
        return {"subject": subject, "excluded": "; ".join(problems)}
    sessions = load_runs(dataset, subject)
    calibration, test = sessions[dataset.sessions[0]], sessions[dataset.sessions[1]]
    decoders = calibrate_gated(cfg, dataset, calibration)
    sfreq, detector_cv = decoders.sfreq, decoders.detector_cv
    rows, timelines, cue_times = [], [], {}
    for run_index, raw in enumerate(test):
        outputs = decoders.replay(raw, cfg)
        cues = _cues(raw, dataset.event_map)
        for threshold in np.round(np.arange(*cfg.idle.threshold_grid), 3):
            score = score_gate(outputs, cues, sfreq, float(threshold), cfg.idle.dwell, cfg)
            rows.append({"subject": subject, "run": run_index, **score})
        outputs["run"] = run_index
        timelines.append(outputs)
        cue_times[run_index] = (cues["sample"].to_numpy() / sfreq).tolist()
    log.info("idle S%03d: detector CV %.3f", subject, detector_cv)
    return {
        "subject": subject,
        "excluded": None,
        "detector_cv": float(detector_cv),
        "scores": rows,
        "timeline": pd.concat(timelines).assign(subject=subject),
        "cue_times": cue_times,
    }


def run_idle(
    cfg: Config, mode: str, *, n_jobs: int | None = None, output_dir: Path | None = None
) -> dict[str, Any]:
    """Idle detection for all subjects of ``online.dataset``; writes curve, summary, figure."""
    dataset_name = cfg.online.dataset
    dataset = cfg.dataset(dataset_name)
    n_jobs = cfg.n_jobs if n_jobs is None else n_jobs
    out = output_dir or cfg.results_dir / dataset_name / f"idle-{mode}"
    subjects = cfg.online.quick_subjects if mode == "quick" else dataset.subjects("full")
    summary: dict[str, Any] = {
        "metadata": run_metadata(dataset=dataset_name, mode=mode, seed=cfg.seed, n_jobs=n_jobs)
    }
    summary["metadata"].update(evaluation="idle detection in the pseudo-online replay")
    with timer() as total_time:
        outcomes = Parallel(n_jobs=n_jobs)(
            delayed(process_subject_idle)(cfg, dataset_name, s) for s in subjects
        )
        valid = [o for o in outcomes if o["excluded"] is None]
        scores = pd.DataFrame([r for o in valid for r in o["scores"]])
        # weight every run by its rest time / trials: average per subject first, then over subjects
        per_subject = scores.groupby(["threshold", "subject"]).mean(numeric_only=True).reset_index()
        curve = (
            per_subject.groupby("threshold")
            .mean(numeric_only=True)
            .drop(columns=["subject", "run"])
        )
        out.mkdir(parents=True, exist_ok=True)
        per_subject.to_csv(out / "per_subject.csv", index=False, float_format="%.4f")
        curve.to_csv(out / "operating_curve.csv", float_format="%.4f")
        default = curve.loc[np.isclose(curve.index, cfg.idle.default_threshold)].iloc[0]
        summary.update(
            n_subjects=len(valid),
            excluded_subjects=[
                {"subject": o["subject"], "reason": o["excluded"]}
                for o in outcomes
                if o["excluded"]
            ],
            settings={
                "dwell_updates": cfg.idle.dwell,
                "dwell_s": cfg.idle.dwell * cfg.online.step,
                "rest_spans_s": cfg.idle.rest_spans,
                "control_span_s": cfg.idle.control_span,
                "default_threshold": cfg.idle.default_threshold,
            },
            detector_cv={
                "mean": float(np.mean([o["detector_cv"] for o in valid])),
                "metric": "balanced accuracy, GroupKFold(5) over trials of day 1",
            },
            default_operating_point={k: float(v) for k, v in default.items()},
            without_gate={"rest_open_share": 1.0, "note": "every update issues a command"},
        )
        example = valid[0]["timeline"].query("run == 0").copy()
        smoothed = smooth(example["p_control"].to_numpy(), cfg.idle.smoothing, cfg.online.step)
        example["p_control_smoothed"] = smoothed
        example["gate_open"] = gate(smoothed, cfg.idle.default_threshold, cfg.idle.dwell)
        plots.plot_idle(curve, example, valid[0]["cue_times"][0], cfg, out / "figures" / "idle.png")
    summary["runtime_seconds"] = {"total": total_time["seconds"]}
    write_json(out / "summary.json", summary)
    log.info("Idle-detection results written to %s", out)
    return summary
