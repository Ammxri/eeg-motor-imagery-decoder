"""Figures (PNG, 150 dpi, English axis labels with units).

Every function draws one figure, saves it and returns the path. The functions
only draw; all numbers come from :mod:`mi_decoder.pipeline`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (CI, servers)

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DPI = 150
CLASS_COLORS = {"left": "#1f77b4", "right": "#d62728"}
MODEL_LABELS = {
    "csp_lda": "CSP + LDA",
    "csp_svm": "CSP + SVM",
    "eegnet": "EEGNet",
    "ea_csp_lda": "EA + CSP + LDA",
    "mdm": "MDM",
    "ts_lr": "TS + LR",
}
MODEL_COLORS = {
    "csp_lda": "#7f7f7f",
    "csp_svm": "#2ca02c",
    "eegnet": "#9467bd",
    "ea_csp_lda": "#ff7f0e",
    "mdm": "#17becf",
    "ts_lr": "#1f4e9a",
}
#: Short names of the pre-processing variants (step-14) for axis labels.
VARIANT_LABELS = {
    "default": "8–30 Hz",
    "notch": "+ notch",
    "ica_eog": "+ ICA (eyes)",
    "eog_regression": "+ EOG regression",
    "reject_train": "+ reject trials",
}


def variant_label(name: str) -> str:
    """Axis label of a variant; band variants ``bp_<l>_<h>`` become ``<l>–<h> Hz``."""
    if name.startswith("bp_"):
        low, high = name[3:].split("_")
        return f"{low}–{high} Hz"
    return VARIANT_LABELS.get(name, name)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_filter_response(h: np.ndarray, sfreq: float, l_freq: float, h_freq: float, path: Path):
    """Magnitude response of the band-pass FIR filter (FR-03)."""
    freqs = np.linspace(0, sfreq / 2, 2048)
    response = np.abs(np.fft.rfft(h, n=2 * (len(freqs) - 1)))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(freqs, 20 * np.log10(np.maximum(response, 1e-12)), color="k", lw=1.2)
    ax.axvspan(
        l_freq, h_freq, color="#2ca02c", alpha=0.12, label=f"pass band {l_freq:g}–{h_freq:g} Hz"
    )
    ax.set(xlabel="Frequency (Hz)", ylabel="Gain (dB)", ylim=(-80, 5), xlim=(0, sfreq / 2))
    ax.set_title(f"Zero-phase FIR band-pass, {len(h)} taps at {sfreq:g} Hz")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_psd_before_after(
    raw_before: mne.io.BaseRaw, raw_after: mne.io.BaseRaw, l_freq: float, h_freq: float, path: Path
):
    """Channel-averaged spectrum before and after the band-pass (FR-03)."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for raw, label, color in ((raw_before, "before", "#7f7f7f"), (raw_after, "after", "k")):
        spectrum = raw.compute_psd(fmax=raw.info["sfreq"] / 2, verbose="error")
        power = spectrum.get_data().mean(axis=0) * 1e12  # V²/Hz → µV²/Hz
        ax.plot(
            spectrum.freqs, 10 * np.log10(power), color=color, lw=1.2, label=f"{label} filtering"
        )
    ax.axvspan(l_freq, h_freq, color="#2ca02c", alpha=0.12)
    ax.set(xlabel="Frequency (Hz)", ylabel="Power (dB re 1 µV²/Hz)")
    ax.set_title("Power spectral density, mean over channels")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_psd_c3_c4(freqs: np.ndarray, psd: dict[str, np.ndarray], n_subjects: int, path: Path):
    """Group-mean spectrum at C3 and C4 for each class (FR-13).

    Parameters
    ----------
    freqs : ndarray, shape (F,)
        Frequencies in Hz.
    psd : dict
        ``{"left": array (2, F), "right": array (2, F)}`` in dB, rows C3 and C4.
    n_subjects : int
        Number of averaged subjects (shown in the title).
    path : Path
        Output file.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for idx, (ax, channel) in enumerate(zip(axes, ("C3", "C4"), strict=True)):
        for label in ("left", "right"):
            ax.plot(
                freqs, psd[label][idx], color=CLASS_COLORS[label], lw=1.5, label=f"{label} hand"
            )
        ax.axvspan(8, 12, color="#ff7f0e", alpha=0.08)
        ax.axvspan(13, 30, color="#2ca02c", alpha=0.06)
        ax.set(title=f"{channel} ({'left' if channel == 'C3' else 'right'} hemisphere)")
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Power (dB re 1 µV²/Hz)")
    axes[0].legend(frameon=False, title="Imagined")
    fig.suptitle(f"Spectra during imagery (0.5–3.5 s), mean of {n_subjects} subjects", y=1.02)
    return _save(fig, path)


def plot_erd_maps(times: np.ndarray, freqs: np.ndarray, tfr: dict[str, np.ndarray], path: Path):
    """ERD/ERS time-frequency maps at C3/C4, percent change from baseline (FR-14).

    Parameters
    ----------
    times, freqs : ndarray
        Time (s, relative to the cue) and frequency (Hz) axes.
    tfr : dict
        ``{"left": array (2, F, T), "right": array (2, F, T)}`` in percent.
    path : Path
        Output file.
    """
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    limit = 40
    image = None
    for row, label in enumerate(("left", "right")):
        for col, channel in enumerate(("C3", "C4")):
            ax = axes[row, col]
            image = ax.pcolormesh(
                times,
                freqs,
                tfr[label][col],
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                shading="auto",
            )
            ax.axvline(0, color="k", lw=0.8, ls="--")
            ax.set_title(f"{channel}, imagined {label} hand")
            if row == 1:
                ax.set_xlabel("Time after cue (s)")
            if col == 0:
                ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(image, ax=axes, label="Power change from baseline (%)", shrink=0.8)
    fig.suptitle("Event-related (de)synchronisation, blue = ERD", y=0.98)
    return _save(fig, path)


def plot_csp_patterns(csp, info: mne.Info, subject: int, accuracy: float, path: Path):
    """Scalp maps of the CSP patterns of one example subject (FR-05, FR-13)."""
    spatial_filter = mne.decoding.get_spatial_filter_from_estimator(csp, info=info)
    fig = spatial_filter.plot_patterns(
        components=list(range(csp.n_components)),
        ch_type="eeg",
        units="Pattern (AU)",
        name_format="CSP %d",
        size=1.6,
        show=False,
    )
    fig.suptitle(
        f"CSP patterns, subject {subject} (fit on all trials for display only; "
        f"CV accuracy {accuracy:.2f})",
        fontsize=9,
    )
    return _save(fig, path)


def plot_subject_accuracies(
    per_subject: pd.DataFrame, model: str, threshold: float, alpha: float, path: Path
):
    """Accuracy of every subject, sorted, with chance and significance lines (FR-13)."""
    data = per_subject[per_subject["model"] == model].sort_values("accuracy").reset_index()
    fig, ax = plt.subplots(figsize=(max(6, 0.09 * len(data) + 3), 3.6))
    colors = [MODEL_COLORS[model] if acc >= threshold else "#c7c7c7" for acc in data["accuracy"]]
    ax.bar(np.arange(len(data)), data["accuracy"], color=colors, width=0.8)
    ax.axhline(0.5, color="k", lw=1, ls="--", label="chance (0.5)")
    ax.axhline(
        threshold, color="#d62728", lw=1, ls=":", label=f"binomial p < {alpha:g} ({threshold:.2f})"
    )
    ax.set(ylim=(0.3, 1.0), xlim=(-0.6, len(data) - 0.4), ylabel="Accuracy on held-out trials")
    if len(data) <= 20:
        ax.set_xticks(np.arange(len(data)), [f"S{s}" for s in data["subject"]], rotation=90)
        ax.set_xlabel("Subject")
    else:
        ax.set_xticks([])
        ax.set_xlabel(f"{len(data)} subjects, sorted by accuracy")
    n_above = int(np.sum(data["accuracy"] >= threshold))
    ax.set_title(
        f"{MODEL_LABELS[model]}: {n_above} of {len(data)} subjects above the binomial threshold"
    )
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, path)


def plot_confusion(confusion: np.ndarray, model: str, path: Path):
    """Row-normalised confusion matrix summed over subjects and folds (FR-13)."""
    rates = confusion / confusion.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{rates[i, j]:.2f}\n(n={confusion[i, j]})",
                ha="center",
                va="center",
                color="white" if rates[i, j] > 0.6 else "black",
                fontsize=9,
            )
    ax.set_xticks([0, 1], ["left", "right"])
    ax.set_yticks([0, 1], ["left", "right"])
    ax.set(
        xlabel="Predicted class", ylabel="True class", title=f"{MODEL_LABELS[model]}, all subjects"
    )
    return _save(fig, path)


def plot_model_comparison(per_subject: pd.DataFrame, tests: pd.DataFrame, path: Path):
    """Per-subject accuracy of every model, paired lines and Wilcoxon p-values (FR-10)."""
    models = [m for m in MODEL_LABELS if m in set(per_subject["model"])]
    wide = per_subject.pivot(index="subject", columns="model", values="accuracy")[models]
    fig, ax = plt.subplots(figsize=(1.8 * len(models) + 2, 4))
    positions = np.arange(len(models))
    for _, row in wide.iterrows():
        ax.plot(positions, row.values, color="#c7c7c7", lw=0.6, zorder=1)
    for pos, model in zip(positions, models, strict=True):
        ax.scatter(np.full(len(wide), pos), wide[model], s=10, color=MODEL_COLORS[model], zorder=2)
        ax.boxplot(
            wide[model],
            positions=[pos],
            widths=0.35,
            showfliers=False,
            zorder=3,
            medianprops={"color": "k"},
        )
    ax.axhline(0.5, color="k", lw=1, ls="--")
    ax.set_xticks(positions, [MODEL_LABELS[m] for m in models])
    ax.set(ylabel="Accuracy per subject", ylim=(0.2, 1.05), xlim=(-0.6, len(models) - 0.4))
    lines = [
        f"{MODEL_LABELS[r.model_a]} vs {MODEL_LABELS[r.model_b]}: "
        f"Δ={r.mean_difference:+.3f}, p={r.pvalue:.3g}"
        for r in tests.itertuples()
    ]
    ax.set_title("Paired Wilcoxon tests\n" + "\n".join(lines), fontsize=8)
    return _save(fig, path)


def plot_time_resolved(table: pd.DataFrame, window: tuple[float, float], path: Path):
    """Group accuracy over time from the sliding-window decoding (FR-14)."""
    grouped = table.groupby("center")["accuracy"]
    mean, sem = grouped.mean(), grouped.sem().fillna(0)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(mean.index, mean.values, color="k", lw=1.5, label="CSP + LDA, mean ± SEM")
    ax.fill_between(mean.index, mean - sem, mean + sem, color="k", alpha=0.15)
    ax.axhline(0.5, color="k", lw=1, ls="--", label="chance")
    ax.axvline(0, color="#d62728", lw=1, label="cue")
    ax.axvspan(*window, color="#2ca02c", alpha=0.12, label="classification window")
    ax.set(xlabel="Window centre, time after cue (s)", ylabel="Accuracy on held-out trials")
    ax.set_title(f"Decoding over time, 0.5 s windows, {table['subject'].nunique()} subjects")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_learning_curves(histories: list[dict[str, list[float]]], path: Path):
    """EEGNet training and validation loss of every fold and subject (FR-11)."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for history in histories:
        ax.plot(history["train_loss"], color="#1f77b4", alpha=0.25, lw=0.8)
        ax.plot(history["valid_loss"], color="#ff7f0e", alpha=0.25, lw=0.8)
    ax.plot([], [], color="#1f77b4", label="training loss")
    ax.plot([], [], color="#ff7f0e", label="validation loss")
    ax.set(
        xlabel="Epoch",
        ylabel="Cross-entropy loss",
        title=f"EEGNet learning curves ({len(histories)} folds)",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_loso_vs_within(paired: pd.DataFrame, threshold: float, path: Path):
    """Accuracy of every subject within-subject (x) and leave-one-subject-out (y), per model.

    Points below the diagonal lose accuracy when the decoder never saw the person.
    """
    models = [m for m in MODEL_LABELS if m in set(paired["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.8), squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        data = paired[paired["model"] == model]
        ax.scatter(data["within"], data["loso"], s=12, color=MODEL_COLORS[model], alpha=0.8)
        ax.plot([0, 1], [0, 1], color="k", lw=0.8)
        for value in (0.5, threshold):
            ls = "--" if value == 0.5 else ":"
            ax.axhline(value, color="#d62728" if ls == ":" else "k", lw=0.8, ls=ls)
            ax.axvline(value, color="#d62728" if ls == ":" else "k", lw=0.8, ls=ls)
        ax.set(xlim=(0.25, 1.02), ylim=(0.25, 1.02), aspect="equal")
        ax.set_xlabel("Within-subject accuracy")
        ax.set_title(f"{MODEL_LABELS[model]} (n = {len(data)})", fontsize=10)
    axes[0][0].set_ylabel("Leave-one-subject-out accuracy")
    fig.suptitle("Trained on the same person (x) vs. on all other people (y)", y=1.02)
    return _save(fig, path)


def plot_literature(table: pd.DataFrame, path: Path):
    """Plot the published value (black) and ours (blue) for every literature yardstick."""
    labels = [f"{r.dataset}: {r.model}\n{r.evaluation} [{r.metric}]" for r in table.itertuples()]
    positions = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(table) + 1.2))
    for pos, r in zip(positions, table.itertuples(), strict=True):
        if not np.isnan(r.ours):
            ax.plot([r.published, r.ours], [pos, pos], color="#c7c7c7", lw=2, zorder=1)
            ax.scatter(r.ours, pos, color="#1f77b4", s=45, zorder=3)
        ax.scatter(r.published, pos, color="k", marker="D", s=35, zorder=2)
    ax.scatter([], [], color="k", marker="D", label="published")
    ax.scatter([], [], color="#1f77b4", label="ours (closest protocol)")
    ax.axvline(0.5, color="k", lw=0.8, ls="--")
    ax.set_yticks(positions, labels, fontsize=7.5)
    ax.set(xlim=(0.4, 1.0), xlabel="Accuracy or ROC-AUC (mean over subjects)")
    ax.set_title("Our results next to published numbers (protocol differences in the table)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def plot_online(
    curve: pd.Series, latency_ms: np.ndarray, per_run: pd.DataFrame, step_ms: float, path: Path
):
    """Plot pseudo-online accuracy over time, processing latency and drift over the runs."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    ax = axes[0]
    ax.plot(curve.index, curve.values, color="k", lw=1.5)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.axvline(0, color="#d62728", lw=1)
    ax.set(xlabel="Time after cue (s)", ylabel="Accuracy of the online output")
    ax.set_title("Decoder output over the trial", fontsize=10)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.hist(latency_ms, bins=60, color="#1f77b4")
    ax.axvline(step_ms, color="#d62728", lw=1, label=f"update step ({step_ms:g} ms)")
    ax.set_xscale("log")
    ax.set(xlabel="Processing time per packet (ms, log scale)", ylabel="Count")
    ax.set_title(f"Latency: median {np.median(latency_ms):.2f} ms", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    grouped = per_run.groupby("run")
    mean, sem = grouped["accuracy"].mean(), grouped["accuracy"].sem().fillna(0)
    ax.errorbar(
        mean.index + 1,
        mean.values,
        yerr=sem.values,
        color="k",
        marker="o",
        capsize=3,
        label="trial accuracy",
    )
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set(xlabel="Run on day 2", ylabel="Accuracy (mean ± SEM)", ylim=(0.3, 1.0))
    twin = ax.twinx()
    twin.plot(
        mean.index + 1,
        grouped["rest_bias"].mean().values,
        color="#ff7f0e",
        marker="s",
        label="bias at rest",
    )
    twin.set_ylabel("Mean P(right) − 0.5 before the cue", color="#ff7f0e")
    ax.set_title("Drift over the runs of the test day", fontsize=10)
    return _save(fig, path)


def plot_idle(curve: pd.DataFrame, timeline: pd.DataFrame, cue_times: list[float], cfg, path: Path):
    """Plot the idle-detection operating curve and an example run of the replay.

    ``timeline`` needs ``time_s, p_right, p_control_smoothed, gate_open``; the grey bands
    are the windows in which the participant was asked to imagine a movement.
    """
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 2]}, layout="constrained"
    )
    ax = axes[0]
    x, y = curve["false_activations_per_min"], curve["true_activation_rate"]
    ax.plot(x, y, marker="o", color="k", ms=4)
    default = np.isclose(curve.index, cfg.idle.default_threshold)
    ax.plot(x[default], y[default], marker="o", color="#d62728", ms=8, ls="none")
    # label the default and every point that is not crowded by an already labelled one
    span_x, span_y = np.ptp(x) or 1.0, np.ptp(y) or 1.0
    order = sorted(curve.index, key=lambda t: not np.isclose(t, cfg.idle.default_threshold))
    labelled: list[tuple[float, float]] = []
    for threshold in order:
        px, py = (
            curve.loc[threshold, "false_activations_per_min"],
            curve.loc[threshold, "true_activation_rate"],
        )
        if all(abs(px - lx) / span_x > 0.08 or abs(py - ly) / span_y > 0.08 for lx, ly in labelled):
            labelled.append((px, py))
            ax.annotate(
                f"{threshold:.2f}", (px, py), fontsize=7, xytext=(4, -9), textcoords="offset points"
            )
    ax.set(xlabel="False activations per minute of rest", ylabel="Trials with an activation")
    ax.set_title(
        f"Operating curve (labels: threshold; red: default; dwell {cfg.idle.dwell} updates)",
        fontsize=9,
    )
    ax.grid(alpha=0.3)
    ax = axes[1]
    t = timeline["time_s"].to_numpy()
    end = min(t[-1], t[0] + 90)
    start, stop = cfg.idle.control_span
    for i, cue in enumerate(c for c in cue_times if c < end):
        ax.axvspan(
            cue + start, cue + stop, color="0.85", lw=0, label="imagery window" if i == 0 else None
        )
    ax.plot(t, timeline["p_control_smoothed"], color="#2ca02c", lw=1, label="P(control), smoothed")
    ax.plot(t, timeline["p_right"], color="#1f77b4", lw=0.7, alpha=0.6, label="P(right)")
    ax.fill_between(
        t,
        0.97,
        1.0,
        where=timeline["gate_open"].to_numpy(),
        color="#2ca02c",
        lw=0,
        label="gate open",
    )
    ax.axhline(cfg.idle.default_threshold, color="#2ca02c", lw=0.8, ls=":")
    ax.set(xlabel="Time in run (s)", ylabel="Probability", ylim=(0, 1), xlim=(t[0], end))
    ax.set_title("Example run of the test day (first 90 s)", fontsize=9, loc="right")
    ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    return _save(fig, path)


def plot_variant_differences(
    per_subject: pd.DataFrame, variants: list[str], models: list[str], path: Path
):
    """Accuracy change against the default pre-processing, per subject, variant and model."""
    wide = per_subject.pivot_table(index="subject", columns=["variant", "model"], values="accuracy")
    others = [v for v in variants if v != "default"]
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.4 * len(models), 3.8), sharey=True, squeeze=False
    )
    rng = np.random.default_rng(0)
    for ax, model in zip(axes[0], models, strict=True):
        base = wide[("default", model)]
        for pos, variant in enumerate(others):
            delta = (wide[(variant, model)] - base).to_numpy()
            jitter = rng.uniform(-0.12, 0.12, len(delta))
            ax.scatter(pos + jitter, delta, s=6, color=MODEL_COLORS[model], alpha=0.6, zorder=2)
            ax.boxplot(
                delta,
                positions=[pos],
                widths=0.45,
                showfliers=False,
                zorder=3,
                medianprops={"color": "k"},
            )
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(
            range(len(others)), [variant_label(v) for v in others], rotation=45, ha="right"
        )
        ax.set_title(f"{MODEL_LABELS[model]} (8–30 Hz: {base.mean():.3f})", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("Accuracy minus default (per subject)")
    fig.suptitle("Pre-processing variants on the same folds", fontsize=10)
    return _save(fig, path)


def plot_riemann_vs_csp(per_subject: pd.DataFrame, models: list[str], path: Path):
    """Per-subject accuracy of each Riemannian model against CSP + LDA (default variant)."""
    default = per_subject[per_subject["variant"] == "default"]
    wide = default.pivot(index="subject", columns="model", values="accuracy")
    others = [m for m in models if m != "csp_lda"]
    fig, axes = plt.subplots(1, len(others), figsize=(3.6 * len(others), 3.6), squeeze=False)
    for ax, model in zip(axes[0], others, strict=True):
        ax.scatter(wide["csp_lda"], wide[model], s=12, color=MODEL_COLORS[model], zorder=2)
        ax.plot([0, 1], [0, 1], color="k", lw=1)
        ax.axhline(0.5, color="k", lw=0.6, ls="--")
        ax.axvline(0.5, color="k", lw=0.6, ls="--")
        delta = wide[model] - wide["csp_lda"]
        ax.set(
            xlim=(0.2, 1.02),
            ylim=(0.2, 1.02),
            xlabel="CSP + LDA accuracy",
            ylabel=f"{MODEL_LABELS[model]} accuracy",
            aspect="equal",
        )
        ax.set_title(
            f"{MODEL_LABELS[model]} − CSP + LDA: {delta.mean():+.3f}\n"
            f"better for {(delta > 0).sum()}, worse for {(delta < 0).sum()} subjects",
            fontsize=9,
        )
        ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_seed_stability(tests: pd.DataFrame, reference: set[int], alpha: float, path: Path):
    """Accuracy range over fold seeds per subject, and how many seeds are significant.

    Parameters
    ----------
    tests : DataFrame
        One row per subject and seed with ``accuracy`` and ``pvalue`` (one scheme).
    reference : set of int
        Subjects above chance in the main run.
    alpha : float
        Significance level.
    path : Path
        PNG file to write.
    """
    accuracy = tests.pivot(index="subject", columns="seed", values="accuracy")
    counts = (tests.pivot(index="subject", columns="seed", values="pvalue") < alpha).sum(axis=1)
    n_seeds = accuracy.shape[1]
    order = accuracy.mean(axis=1).sort_values().index
    accuracy, counts = accuracy.loc[order], counts.loc[order]
    in_main = counts.index.isin(reference)
    colors = np.where(in_main, "#d62728", "#7f7f7f")
    labels = {True: f"above chance in the main run ({in_main.sum()})", False: "not above chance"}
    x = np.arange(len(order))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, height_ratios=[1.4, 1])
    axes[0].vlines(x, accuracy.min(axis=1), accuracy.max(axis=1), color=colors, lw=1.6, alpha=0.6)
    for flag, label in labels.items():
        show = in_main == flag
        color = "#d62728" if flag else "#7f7f7f"
        axes[0].plot(x[show], accuracy.mean(axis=1)[show], "o", ms=3, color=color, label=label)
        axes[1].bar(x[show], counts[show], width=0.8, color=color)
    axes[0].axhline(0.5, color="k", lw=0.8, ls="--")
    axes[0].set(ylabel="Accuracy: mean and range", title=f"CSP + LDA, {n_seeds} new fold shuffles")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[1].set(
        xlabel="Subjects, sorted by mean accuracy",
        ylabel=f"Shuffles with p < {alpha:g}",
        ylim=(0, n_seeds * 1.03),
        xticks=[],
    )
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    return _save(fig, path)


def plot_line_noise(
    freqs: np.ndarray,
    psd_db: np.ndarray,
    peak_db: np.ndarray,
    line_freq: float,
    band: tuple[float, float],
    path: Path,
):
    """Group spectrum before any filter and how far the mains peak stands out per subject."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=(1.6, 1))
    left.plot(freqs, psd_db, color="k", lw=1)
    left.axvspan(*band, color="#2ca02c", alpha=0.12, label=f"band-pass {band[0]:g}–{band[1]:g} Hz")
    left.axvline(line_freq, color="#d62728", lw=1, ls="--", label=f"mains {line_freq:g} Hz")
    left.set(
        xlabel="Frequency (Hz)",
        ylabel="Power (dB re 1 µV²/Hz)",
        title="Mean spectrum, average reference, no filter",
    )
    left.legend(frameon=False, fontsize=8)
    left.grid(alpha=0.3)
    right.hist(peak_db, bins=20, color="#7f7f7f")
    right.set(
        xlabel=f"{line_freq:g} Hz peak over neighbours (dB)",
        ylabel="Subjects",
        title="Mains peak per subject",
    )
    right.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    right.grid(alpha=0.3)
    return _save(fig, path)
