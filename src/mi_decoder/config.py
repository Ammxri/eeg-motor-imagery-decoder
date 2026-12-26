"""Load and validate the YAML configuration.

All parameters that influence a result are read from ``configs/default.yaml``.
The dataclasses below mirror the sections of that file one to one, so a typo in
the YAML file raises an error instead of being silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

#: Repository root (works for the editable install used in this project).
REPO_ROOT = Path(__file__).resolve().parents[2]
#: Default configuration file.
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

MODES = ("quick", "full")


@dataclass(frozen=True)
class DatasetConfig:
    """Settings that differ between the two datasets."""

    name: str
    n_subjects: int
    quick_subjects: tuple[int, ...]
    runs: tuple[int, ...]
    sessions: tuple[str, ...]
    event_map: dict[str, str]
    expected_sfreq: float
    n_eeg_channels: int
    min_trials_per_class: int
    classification_window: tuple[float, float]
    evaluation: str

    def subjects(self, mode: str) -> list[int]:
        """Return the subject IDs for a run mode.

        Parameters
        ----------
        mode : {"quick", "full"}
            ``quick`` uses a handful of subjects, ``full`` uses all of them.

        Returns
        -------
        list of int
            Subject IDs (1-based, as in the original datasets).
        """
        _check_mode(mode)
        if mode == "quick":
            return list(self.quick_subjects)
        return list(range(1, self.n_subjects + 1))


@dataclass(frozen=True)
class PreprocessingConfig:
    """Re-referencing, band-pass filter and epoch window."""

    reference: str = "average"
    l_freq: float = 8.0
    h_freq: float = 30.0
    fir_design: str = "firwin"
    skip_by_annotation: str = "edge"
    display_window: tuple[float, float] = (-1.0, 4.0)


@dataclass(frozen=True)
class CSPConfig:
    """Common Spatial Patterns: fixed baseline values and the search grid."""

    n_components: int = 4
    reg: str | None = None
    grid_n_components: tuple[int, ...] = (2, 4, 6)
    grid_reg: tuple[str | None, ...] = (None, "ledoit_wolf")


@dataclass(frozen=True)
class SVMConfig:
    """Support vector machine search grid."""

    kernels: tuple[str, ...] = ("linear", "rbf")
    C: tuple[float, ...] = (0.1, 1.0, 10.0)
    inner_folds: int = 5


@dataclass(frozen=True)
class EvaluationConfig:
    """Cross-validation, permutation test and time-resolved decoding."""

    outer_folds: int = 5
    random_state: int = 42
    n_permutations_quick: int = 20
    n_permutations_full: int = 200
    alpha: float = 0.05
    sliding_window: float = 0.5
    sliding_step: float = 0.1

    def n_permutations(self, mode: str) -> int:
        """Return the number of label permutations for a run mode."""
        _check_mode(mode)
        return self.n_permutations_quick if mode == "quick" else self.n_permutations_full


@dataclass(frozen=True)
class EEGNetConfig:
    """Training settings for EEGNet."""

    enabled: bool = True
    max_epochs: int = 300
    patience: int = 30
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    valid_fraction: float = 0.2
    drop_prob: float = 0.25


@dataclass(frozen=True)
class ReferenceConfig:
    """Reproduction of the official MNE CSP example (plausibility check)."""

    subject: int = 1
    runs: tuple[int, ...] = (6, 10, 14)
    l_freq: float = 7.0
    h_freq: float = 30.0
    n_components: int = 4
    n_splits: int = 10
    test_size: float = 0.2
    random_state: int = 103
    expected_accuracy: float = 0.922
    tolerance: float = 0.05


@dataclass(frozen=True)
class CrossSubjectConfig:
    """Leave-one-subject-out (LOSO): train on all other subjects, test on an unseen one."""

    quick_subjects: dict[str, list[int]] = field(default_factory=dict)
    inner_folds: int = 5
    eegnet_outer_folds: int = 5
    euclidean_alignment: bool = True
    protocols: dict[str, dict[str, Any]] = field(default_factory=dict)

    def subjects(self, dataset: DatasetConfig, mode: str) -> list[int]:
        """Return the subjects of a LOSO run (``quick`` needs enough subjects to train on)."""
        _check_mode(mode)
        if mode == "quick":
            return list(self.quick_subjects[dataset.name])
        return dataset.subjects("full")

    def protocol(self, name: str) -> dict[str, Any]:
        """Return a literature protocol's settings (window, band-pass, sessions)."""
        if name not in self.protocols:
            raise ValueError(f"Unknown protocol {name!r}; choose one of {sorted(self.protocols)}")
        return self.protocols[name]


@dataclass(frozen=True)
class OnlineConfig:
    """Pseudo-online replay: causal filter, sliding window, update rate."""

    dataset: str = "bnci2014_001"
    quick_subjects: tuple[int, ...] = (1, 2, 3)
    filter_order: int = 4
    window: float = 1.0
    step: float = 0.1
    chunk: float = 0.04
    train_window_ends: tuple[float, float] = (1.0, 4.0)
    train_window_step: float = 0.25
    decision_window: tuple[float, float] = (1.0, 4.0)


@dataclass(frozen=True)
class IdleConfig:
    """Idle detection: rest-vs-control gate in front of the left/right decoder."""

    rest_window_ends: tuple[float, ...] = (-0.5, 0.0, 5.0, 5.5)
    rest_spans: tuple[tuple[float, float], ...] = ((-1.5, 0.0), (5.0, 6.0))
    control_span: tuple[float, float] = (0.5, 4.0)
    dwell: int = 3
    smoothing: float = 0.5
    threshold_grid: tuple[float, float, float] = (0.5, 0.96, 0.05)
    default_threshold: float = 0.8


@dataclass(frozen=True)
class DemoConfig:
    """Closed-loop demo video: which recording, how the ball moves."""

    subject: int = 3
    run: int = 0
    seconds: float = 60.0
    speed: float = 0.6
    hit_level: float = 0.8


@dataclass(frozen=True)
class VariantsConfig:
    """Pre-processing variants and Riemannian models on the main run's folds (step-14).

    Every variant changes one thing in front of the epoching (band edges, a
    notch, ICA) or in the training (rejecting high-amplitude trials); the
    subjects, trials and outer folds stay those of ``run``.
    """

    models: tuple[str, ...] = ("csp_lda", "mdm", "ts_lr")
    covariance: str = "oas"
    ts_lr_C: float = 1.0
    line_freq: dict[str, float] = field(default_factory=dict)
    bands: dict[str, list[float]] = field(default_factory=dict)
    ica_n_components: int = 15
    ica_band: tuple[float, float] = (1.0, 40.0)
    ica_threshold: float = 3.0
    eog_channels: dict[str, list[str]] = field(default_factory=dict)
    eog_regression: dict[str, bool] = field(default_factory=dict)
    reject_mad: float = 3.0

    def names(self, dataset: str) -> list[str]:
        """Variants of one dataset in report order; ``default`` is the pre-processing of ``run``.

        ``eog_regression`` needs real EOG electrodes and only appears where
        ``eog_regression[dataset]`` is true.
        """
        eog = ["eog_regression"] if self.eog_regression.get(dataset, False) else []
        return ["default", "notch", *self.bands, "ica_eog", *eog, "reject_train"]


#: Models that ``variants`` can evaluate (``csp_lda`` is required as the link to ``run``).
VARIANT_MODELS = ("csp_lda", "mdm", "ts_lr")


@dataclass(frozen=True)
class StabilityConfig:
    """Per-subject significance under other fold seeds and label shuffles (step-15)."""

    n_new_seeds: int = 20
    n_permutations_quick: int = 200
    n_permutations_full: int = 1000

    def n_permutations(self, mode: str) -> int:
        """Label shuffles for ``quick`` or ``full``."""
        _check_mode(mode)
        return self.n_permutations_quick if mode == "quick" else self.n_permutations_full


@dataclass(frozen=True)
class Config:
    """The complete configuration."""

    seed: int
    n_jobs: int
    results_dir: Path
    datasets: dict[str, DatasetConfig]
    preprocessing: PreprocessingConfig
    csp: CSPConfig
    svm: SVMConfig
    evaluation: EvaluationConfig
    eegnet: EEGNetConfig
    reference: ReferenceConfig
    cross_subject: CrossSubjectConfig
    online: OnlineConfig
    idle: IdleConfig
    demo: DemoConfig
    variants: VariantsConfig
    stability: StabilityConfig

    def dataset(self, name: str) -> DatasetConfig:
        """Return the settings of one dataset or raise a helpful error."""
        if name not in self.datasets:
            raise ValueError(f"Unknown dataset {name!r}; choose one of {sorted(self.datasets)}")
        return self.datasets[name]


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose one of {MODES}")


def _to_tuple(value: Any) -> Any:
    """YAML gives lists; frozen dataclasses store tuples."""
    return tuple(value) if isinstance(value, list) else value


def _section(cls: type, raw: dict[str, Any] | None, **extra: Any) -> Any:
    """Build one dataclass from a YAML mapping and reject unknown keys."""
    raw = dict(raw or {})
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown keys in section {cls.__name__}: {unknown}")
    return cls(**{key: _to_tuple(value) for key, value in raw.items()}, **extra)


def _validate(cfg: Config) -> None:
    pre = cfg.preprocessing
    if not 0 < pre.l_freq < pre.h_freq:
        raise ValueError(f"Need 0 < l_freq < h_freq, got {pre.l_freq} and {pre.h_freq}")
    if pre.reference != "average":
        raise ValueError("Only the average reference is implemented")
    tmin, tmax = pre.display_window
    for ds in cfg.datasets.values():
        start, stop = ds.classification_window
        if not tmin <= start < stop <= tmax:
            raise ValueError(
                f"{ds.name}: classification window {ds.classification_window} must lie "
                f"inside the display window {pre.display_window}"
            )
        if ds.evaluation not in ("cv", "session"):
            raise ValueError(f"{ds.name}: evaluation must be 'cv' or 'session'")
        if ds.evaluation == "session" and len(ds.sessions) != 2:
            raise ValueError(f"{ds.name}: session evaluation needs exactly two sessions")
        if sorted(set(ds.event_map.values())) != ["left", "right"]:
            raise ValueError(f"{ds.name}: event_map must map onto 'left' and 'right'")
    if not 0 < cfg.eegnet.valid_fraction < 1:
        raise ValueError("eegnet.valid_fraction must lie between 0 and 1")
    loso = cfg.cross_subject
    if sorted(loso.quick_subjects) != sorted(cfg.datasets):
        raise ValueError("cross_subject.quick_subjects needs one list per dataset")
    if any(len(s) < loso.inner_folds + 1 for s in loso.quick_subjects.values()):
        raise ValueError("cross_subject: a quick run needs more subjects than inner_folds")
    if loso.inner_folds < 2:
        raise ValueError("cross_subject.inner_folds must be at least 2")
    online = cfg.online
    if cfg.dataset(online.dataset).evaluation != "session":
        raise ValueError("online.dataset needs two sessions (calibrate on one, replay the other)")
    if not 0 < online.chunk <= online.step < online.window:
        raise ValueError("online: need 0 < chunk <= step < window")
    for span in (online.train_window_ends, online.decision_window):
        if not 0 <= span[0] < span[1]:
            raise ValueError(f"online: invalid time span {span} (seconds after the cue)")
    var = cfg.variants
    if "csp_lda" not in var.models or not set(var.models) <= set(VARIANT_MODELS):
        raise ValueError(f"variants.models must contain csp_lda and come from {VARIANT_MODELS}")
    for key in ("line_freq", "eog_channels", "eog_regression"):
        if sorted(getattr(var, key)) != sorted(cfg.datasets):
            raise ValueError(f"variants.{key} needs one entry per dataset")
    for name, band in var.bands.items():
        if name in ("default", "notch", "ica_eog", "eog_regression", "reject_train"):
            raise ValueError(f"variants.bands: {name!r} is a reserved variant name")
        if len(band) != 2 or not 0 < band[0] < band[1]:
            raise ValueError(f"variants.bands.{name}: need [l_freq, h_freq] with 0 < l < h")
    if not 0 < var.ica_band[0] < var.ica_band[1] or var.ica_n_components < 2:
        raise ValueError("variants: invalid ICA band or number of components")
    if var.reject_mad <= 0:
        raise ValueError("variants.reject_mad must be positive")
    stab = cfg.stability
    if stab.n_new_seeds < 2:
        raise ValueError("stability.n_new_seeds must be at least 2")
    for mode in MODES:
        if stab.n_permutations(mode) < cfg.evaluation.n_permutations(mode):
            raise ValueError(f"stability: {mode} needs at least the permutations of the main run")
    keys = {"dataset", "window", "bandpass", "sessions", "models", "source"}
    for name, proto in loso.protocols.items():
        if set(proto) != keys:
            raise ValueError(f"protocol {name}: needs exactly the keys {sorted(keys)}")
        if not set(proto["models"]) <= {"csp_lda", "csp_svm", "ea_csp_lda", "eegnet"}:
            raise ValueError(f"protocol {name}: unknown model in {proto['models']}")
        ds = cfg.dataset(proto["dataset"])
        start, stop = proto["window"]
        if not tmin <= start < stop <= tmax:
            raise ValueError(f"protocol {name}: window must lie inside the display window")
        if proto["sessions"] is not None and not set(proto["sessions"]) <= set(ds.sessions):
            raise ValueError(f"protocol {name}: unknown session in {proto['sessions']}")


def load_config(path: str | Path | None = None) -> Config:
    """Read and validate a YAML configuration file.

    Parameters
    ----------
    path : str | Path | None
        YAML file. ``None`` uses ``configs/default.yaml`` of this repository.

    Returns
    -------
    Config
        Validated, immutable configuration.

    Raises
    ------
    ValueError
        If a key is unknown or a value is inconsistent.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    top_level = {
        "seed",
        "n_jobs",
        "results_dir",
        "datasets",
        "preprocessing",
        "csp",
        "svm",
        "evaluation",
        "eegnet",
        "reference",
        "cross_subject",
        "online",
        "idle",
        "demo",
        "variants",
        "stability",
    }
    unknown = sorted(set(raw) - top_level)
    if unknown:
        raise ValueError(f"Unknown top-level keys: {unknown}")

    results_dir = Path(raw.get("results_dir", "results"))
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir

    cfg = Config(
        seed=int(raw.get("seed", 42)),
        n_jobs=int(raw.get("n_jobs", -1)),
        results_dir=results_dir,
        datasets={
            name: _section(DatasetConfig, values, name=name)
            for name, values in raw["datasets"].items()
        },
        preprocessing=_section(PreprocessingConfig, raw.get("preprocessing")),
        csp=_section(CSPConfig, raw.get("csp")),
        svm=_section(SVMConfig, raw.get("svm")),
        evaluation=_section(EvaluationConfig, raw.get("evaluation")),
        eegnet=_section(EEGNetConfig, raw.get("eegnet")),
        reference=_section(ReferenceConfig, raw.get("reference")),
        cross_subject=_section(CrossSubjectConfig, raw.get("cross_subject")),
        online=_section(OnlineConfig, raw.get("online")),
        idle=_section(IdleConfig, raw.get("idle")),
        demo=_section(DemoConfig, raw.get("demo")),
        variants=_section(VariantsConfig, raw.get("variants")),
        stability=_section(StabilityConfig, raw.get("stability")),
    )
    _validate(cfg)
    return cfg
