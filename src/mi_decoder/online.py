"""Pseudo-online decoding: replay recordings as a live stream and decode them as they arrive.

The offline analyses cut epochs around known cues and filter forwards *and*
backwards (zero phase), i.e. they look into the future. A real BCI only has the
past. This module runs the loop an online system would run, on recorded data:

1. **Calibration** on the first recording day: causal band-pass (Butterworth,
   state carried along), windows of ``online.window`` seconds taken at several
   positions after each cue, CSP + LDA fitted once.
2. **Replay** of the second day run by run, in packets of ``online.chunk``
   seconds as an amplifier would deliver them. Every ``online.step`` seconds the
   decoder classifies the last ``online.window`` seconds and outputs P(right).
3. **Measurement** of what matters online:

   * processing latency of every update (wall clock) against the update step,
   * algorithmic delay (filter group delay, half the window),
   * accuracy over time after the cue and per trial,
   * drift: accuracy and the output's bias in rest periods, run by run.

Nothing of the second day is used for training. The replay is faster than real
time unless ``realtime=True``; the latency is measured either way.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal
from sklearn.base import BaseEstimator
from sklearn.model_selection import GroupKFold, cross_val_score

from mi_decoder import plots
from mi_decoder.config import Config, DatasetConfig
from mi_decoder.data import check_recording, load_runs, load_subject
from mi_decoder.models import make_lda_pipeline
from mi_decoder.utils import get_logger, run_metadata, set_seeds, setup_logging, timer, write_json

log = get_logger("online")


def causal_bandpass(sfreq: float, l_freq: float, h_freq: float, order: int) -> np.ndarray:
    """Butterworth band-pass as second-order sections (causal, for streaming).

    Unlike the zero-phase FIR of the offline analysis this filter only uses past
    samples. The price is a frequency-dependent delay (group delay).
    """
    return signal.butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")


def group_delay_ms(sos: np.ndarray, sfreq: float, freq: float) -> float:
    """Group delay of the causal filter at ``freq`` Hz in milliseconds."""
    b, a = signal.sos2tf(sos)
    _, delay = signal.group_delay((b, a), w=[freq], fs=sfreq)
    return float(delay[0] / sfreq * 1000)


@dataclass
class StreamingDecoder:
    """Causal filter, ring buffer and a fitted classifier for one data stream.

    Parameters
    ----------
    model : BaseEstimator
        Fitted pipeline that maps windows ``(n, C, W)`` to P(right) via ``predict_proba``.
    sos : ndarray
        Second-order sections of the causal band-pass.
    n_channels : int
        Number of EEG channels C.
    window : int
        Window length W in samples.
    step : int
        Samples between two outputs.
    """

    model: BaseEstimator
    sos: np.ndarray
    n_channels: int
    window: int
    step: int
    _zi: np.ndarray = field(init=False, repr=False)
    _buffer: np.ndarray = field(init=False, repr=False)
    _filled: int = field(init=False, default=0)
    _since_output: int = field(init=False, default=0)
    _samples_seen: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Start a new recording: empty buffer, filter state at rest."""
        self._zi = np.zeros((self.sos.shape[0], self.n_channels, 2))
        self._buffer = np.zeros((self.n_channels, self.window))
        self._filled = 0
        self._since_output = 0
        self._samples_seen = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float, float]]:
        """Feed one packet of raw EEG ``(C, n)`` and return the outputs it triggered.

        Returns
        -------
        list of (int, float, float)
            For every output: sample index of the window's last sample (since
            :meth:`reset`), P(right) and the processing time of the packet in
            seconds (from arrival to the output).
        """
        arrival = time.perf_counter()
        chunk = chunk - chunk.mean(axis=0, keepdims=True)  # average reference, sample by sample
        filtered, self._zi = signal.sosfilt(self.sos, chunk, axis=1, zi=self._zi)
        history = np.concatenate([self._buffer, filtered], axis=1)
        outputs = []
        for k in range(filtered.shape[1]):  # outputs land exactly every `step` samples
            self._samples_seen += 1
            self._since_output += 1
            self._filled = min(self._filled + 1, self.window)
            if self._filled == self.window and self._since_output >= self.step:
                self._since_output = 0
                end = self.window + k + 1
                window = history[np.newaxis, :, end - self.window : end]
                proba = float(self.model.predict_proba(window)[0, 1])
                outputs.append((self._samples_seen - 1, proba))
        self._buffer = history[:, -self.window :]
        latency = time.perf_counter() - arrival
        return [(i, p, latency) for i, p in outputs]


def _cues(raw: mne.io.BaseRaw, event_map: dict[str, str]) -> pd.DataFrame:
    """Cue sample (relative to the run start) and label (0 left, 1 right) of every trial."""
    ann = raw.annotations
    keep = np.isin(ann.description, list(event_map))
    samples = raw.time_as_index(ann.onset[keep], use_rounding=True, origin=ann.orig_time)
    labels = [int(event_map[d] == "right") for d in ann.description[keep]]
    return pd.DataFrame({"sample": samples, "label": labels})


def _filtered_run_array(data: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Average reference and causal band-pass of a whole run ``(C, n)``, from a resting state.

    Gives exactly the signal the streaming decoder sees packet by packet.
    """
    data = data - data.mean(axis=0, keepdims=True)
    zi = np.zeros((sos.shape[0], data.shape[0], 2))
    return signal.sosfilt(sos, data, axis=1, zi=zi)[0]


def _filtered_run(raw: mne.io.BaseRaw, sos: np.ndarray) -> np.ndarray:
    """EEG channels of one run, prepared as in :func:`_filtered_run_array`."""
    return _filtered_run_array(raw.copy().pick("eeg").get_data(), sos)


def calibration_windows(
    runs: list[mne.io.BaseRaw], cfg: Config, dataset: DatasetConfig, sos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows of the calibration day, as the streaming decoder will see them.

    For every trial, windows of ``online.window`` seconds *end* at several
    times after the cue (``online.train_window_ends``, step ``online.train_window_step``).
    Windows of the same trial share a group, so cross-validation keeps them together.

    Returns
    -------
    X : ndarray, shape (n_windows, C, W)
    y : ndarray, shape (n_windows,)
    trial : ndarray, shape (n_windows,)
        Trial number (for grouped cross-validation).
    """
    sfreq = runs[0].info["sfreq"]
    width = int(round(cfg.online.window * sfreq))
    first, last = cfg.online.train_window_ends
    ends = np.arange(first, last + 1e-9, cfg.online.train_window_step)
    X, y, trial = [], [], []
    n_trial = 0
    for raw in runs:
        data = _filtered_run(raw, sos)
        for cue in _cues(raw, dataset.event_map).itertuples():
            for end in ends:
                stop = cue.sample + int(round(end * sfreq))
                if stop - width >= 0 and stop <= data.shape[1]:
                    X.append(data[:, stop - width : stop])
                    y.append(cue.label)
                    trial.append(n_trial)
            n_trial += 1
    return np.array(X), np.array(y), np.array(trial)


def replay_run(
    decoder: StreamingDecoder, raw: mne.io.BaseRaw, chunk: int, realtime: bool = False
) -> pd.DataFrame:
    """Play one run packet by packet through the decoder.

    Returns
    -------
    DataFrame
        One row per output: ``sample`` (last sample of the window), ``p_right``,
        ``latency_s`` (processing time of the packet that triggered it).
    """
    decoder.reset()
    data = raw.copy().pick("eeg").get_data()
    sfreq = raw.info["sfreq"]
    rows = []
    start = time.perf_counter()
    for begin in range(0, data.shape[1], chunk):
        if realtime:  # wait until the packet would have arrived from the amplifier
            due = start + (begin + chunk) / sfreq
            time.sleep(max(0.0, due - time.perf_counter()))
        rows.extend(decoder.push(data[:, begin : begin + chunk]))
    return pd.DataFrame(rows, columns=["sample", "p_right", "latency_s"])


def score_run(
    outputs: pd.DataFrame, cues: pd.DataFrame, sfreq: float, cfg: Config
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Accuracy over time after the cue, per-trial decisions and the rest bias of one run.

    Returns
    -------
    over_time : DataFrame
        ``trial, time, correct`` for output times from −1 to 4 s around each cue.
    trials : DataFrame
        ``trial, label, p_mean, correct``: decision = mean P(right) over
        ``online.decision_window`` > 0.5.
    rest : dict
        Mean P(right) − 0.5 in the second before each cue (bias while nothing is imagined).
    """
    times = outputs["sample"].to_numpy() / sfreq
    p = outputs["p_right"].to_numpy()
    grid = np.round(np.arange(-1.0, 4.0 + 1e-9, cfg.online.step), 3)
    over, decisions, rest = [], [], []
    start, stop = cfg.online.decision_window
    for n, cue in enumerate(cues.itertuples()):
        t_cue = cue.sample / sfreq
        index = np.searchsorted(times, t_cue + grid)
        valid = index < len(times)
        for t, i in zip(grid[valid], index[valid], strict=True):
            if abs(times[i] - (t_cue + t)) < cfg.online.step:
                over.append((n, t, int((p[i] > 0.5) == bool(cue.label))))
        inside = (times >= t_cue + start) & (times <= t_cue + stop)
        if inside.any():
            p_mean = float(p[inside].mean())
            decisions.append((n, cue.label, p_mean, int((p_mean > 0.5) == bool(cue.label))))
        before = (times >= t_cue - 1.0) & (times < t_cue)
        if before.any():
            rest.append(float(p[before].mean() - 0.5))
    over_time = pd.DataFrame(over, columns=["trial", "time", "correct"])
    trials = pd.DataFrame(decisions, columns=["trial", "label", "p_mean", "correct"])
    return over_time, trials, {"rest_bias": float(np.mean(rest)) if rest else np.nan}


def process_subject_online(
    cfg: Config, dataset_name: str, subject: int, realtime: bool = False
) -> dict[str, Any]:
    """Calibrate on day 1, replay day 2 run by run, score latency, accuracy and drift."""
    setup_logging()
    mne.set_log_level("WARNING")
    set_seeds(cfg.seed)
    dataset = cfg.dataset(dataset_name)
    problems = check_recording(load_subject(dataset, subject), dataset)
    if problems:
        return {"subject": subject, "excluded": "; ".join(problems)}
    sessions = load_runs(dataset, subject)
    calibration_runs = sessions[dataset.sessions[0]]
    test_runs = sessions[dataset.sessions[1]]
    sfreq = calibration_runs[0].info["sfreq"]
    sos = causal_bandpass(
        sfreq, cfg.preprocessing.l_freq, cfg.preprocessing.h_freq, cfg.online.filter_order
    )
    X, y, trial = calibration_windows(calibration_runs, cfg, dataset, sos)
    n_channels = X.shape[1]
    model = make_lda_pipeline(cfg.csp.n_components, cfg.csp.reg, rank=n_channels - 1)
    with mne.utils.use_log_level("warning"):
        calib_cv = cross_val_score(model, X, y, groups=trial, cv=GroupKFold(5)).mean()
        model.fit(X, y)
    decoder = StreamingDecoder(
        model,
        sos,
        n_channels,
        window=int(round(cfg.online.window * sfreq)),
        step=int(round(cfg.online.step * sfreq)),
    )
    chunk = int(round(cfg.online.chunk * sfreq))
    over_all, per_run, latencies = [], [], []
    for run_index, raw in enumerate(test_runs):
        outputs = replay_run(decoder, raw, chunk, realtime=realtime)
        over_time, trials, rest = score_run(outputs, _cues(raw, dataset.event_map), sfreq, cfg)
        over_time["run"] = run_index
        over_all.append(over_time)
        latencies.append(outputs["latency_s"].to_numpy())
        per_run.append(
            {
                "subject": subject,
                "run": run_index,
                "n_trials": len(trials),
                "accuracy": float(trials["correct"].mean()),
                **rest,
            }
        )
    latency = np.concatenate(latencies)
    over = pd.concat(over_all)
    over["subject"] = subject
    log.info(
        "online S%03d: calibration CV %.3f, day-2 accuracy %.3f, latency median %.1f ms",
        subject,
        calib_cv,
        np.mean([r["accuracy"] for r in per_run]),
        np.median(latency) * 1000,
    )
    return {
        "subject": subject,
        "excluded": None,
        "calibration_cv": float(calib_cv),
        "calibration_windows": int(len(y)),
        "per_run": per_run,
        "over_time": over,
        "latency_ms": latency * 1000,
        "sfreq": sfreq,
        "group_delay_ms": group_delay_ms(sos, sfreq, 12.0),
    }


def run_online(
    cfg: Config,
    mode: str,
    *,
    n_jobs: int | None = None,
    output_dir: Path | None = None,
    realtime: bool = False,
) -> dict[str, Any]:
    """Pseudo-online evaluation of all subjects of ``online.dataset``.

    Writes ``per_run.csv``, ``per_subject.csv``, ``over_time.csv``,
    ``summary.json`` and figures to ``results/<dataset>/online-<mode>/``.
    """
    dataset_name = cfg.online.dataset
    dataset = cfg.dataset(dataset_name)
    n_jobs = cfg.n_jobs if n_jobs is None else n_jobs
    out = output_dir or cfg.results_dir / dataset_name / f"online-{mode}"
    subjects = cfg.online.quick_subjects if mode == "quick" else dataset.subjects("full")
    summary: dict[str, Any] = {
        "metadata": run_metadata(dataset=dataset_name, mode=mode, seed=cfg.seed, n_jobs=n_jobs)
    }
    summary["metadata"].update(evaluation="pseudo-online replay", realtime=realtime)
    with timer() as total_time:
        outcomes = Parallel(n_jobs=n_jobs)(
            delayed(process_subject_online)(cfg, dataset_name, s, realtime) for s in subjects
        )
        valid = [o for o in outcomes if o["excluded"] is None]
        excluded = [
            {"subject": o["subject"], "reason": o["excluded"]} for o in outcomes if o["excluded"]
        ]
        per_run = pd.DataFrame([r for o in valid for r in o["per_run"]])
        over = pd.concat([o["over_time"] for o in valid])
        per_subject = pd.DataFrame(
            {
                "subject": o["subject"],
                "calibration_cv": o["calibration_cv"],
                "online_accuracy": per_run.loc[
                    per_run["subject"] == o["subject"], "accuracy"
                ].mean(),
                "latency_median_ms": float(np.median(o["latency_ms"])),
                "latency_p99_ms": float(np.percentile(o["latency_ms"], 99)),
            }
            for o in valid
        )
        latency = np.concatenate([o["latency_ms"] for o in valid])
        curve = over.groupby("time")["correct"].mean()
        out.mkdir(parents=True, exist_ok=True)
        per_run.to_csv(out / "per_run.csv", index=False, float_format="%.4f")
        per_subject.to_csv(out / "per_subject.csv", index=False, float_format="%.4f")
        curve.rename("accuracy").to_csv(out / "accuracy_over_time.csv", float_format="%.4f")
        step_ms = cfg.online.step * 1000
        summary.update(
            n_subjects=len(valid),
            excluded_subjects=excluded,
            settings={
                "window_s": cfg.online.window,
                "step_s": cfg.online.step,
                "chunk_s": cfg.online.chunk,
                "decision_window_s": list(cfg.online.decision_window),
                "filter": f"Butterworth band-pass {cfg.preprocessing.l_freq:g}-"
                f"{cfg.preprocessing.h_freq:g} Hz, order {cfg.online.filter_order}, causal",
            },
            calibration_cv={"mean": float(per_subject["calibration_cv"].mean())},
            online_accuracy={
                "mean": float(per_subject["online_accuracy"].mean()),
                "sd": float(per_subject["online_accuracy"].std(ddof=1)),
            },
            latency_ms={
                "median": float(np.median(latency)),
                "p99": float(np.percentile(latency, 99)),
                "max": float(latency.max()),
                "step": step_ms,
                "share_over_step": float(np.mean(latency > step_ms)),
            },
            algorithmic_delay_ms={
                "group_delay_at_12Hz": float(np.mean([o["group_delay_ms"] for o in valid])),
                "half_window": cfg.online.window * 500,
            },
            peak_accuracy_over_time={
                "accuracy": float(curve.max()),
                "time_after_cue_s": float(curve.idxmax()),
            },
            drift={
                "accuracy_per_run": per_run.groupby("run")["accuracy"].mean().round(4).tolist(),
                "rest_bias_per_run": per_run.groupby("run")["rest_bias"].mean().round(4).tolist(),
                "slope_per_run": float(np.polyfit(per_run["run"], per_run["accuracy"], 1)[0]),
            },
        )
        plots.plot_online(curve, latency, per_run, step_ms, out / "figures" / "online.png")
    summary["runtime_seconds"] = {"total": total_time["seconds"]}
    write_json(out / "summary.json", summary)
    log.info("Online results written to %s", out)
    return summary
