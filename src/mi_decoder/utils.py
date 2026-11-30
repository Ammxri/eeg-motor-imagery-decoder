"""Seeds, logging, data path, run metadata and small I/O helpers."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from mi_decoder.config import REPO_ROOT

LOGGER_NAME = "mi_decoder"

#: Packages whose versions are stored with every run.
TRACKED_PACKAGES = (
    "mi-decoder",
    "mne",
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "matplotlib",
    "torch",
    "braindecode",
    "skorch",
    "moabb",
)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the package logger or one of its children."""
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


def setup_logging(level: int = logging.INFO) -> None:
    """Send package log messages to stderr with a timestamp."""
    logger = get_logger()
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)


def set_seeds(seed: int) -> None:
    """Seed Python's ``random``, NumPy and PyTorch.

    Parameters
    ----------
    seed : int
        The global seed from the configuration.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (legacy global state used by some libraries)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a declared dependency
        return
    torch.manual_seed(seed)


def load_dotenv(path: str | Path = REPO_ROOT / ".env") -> None:
    """Read ``KEY=VALUE`` lines from a ``.env`` file into the environment.

    Existing environment variables win, empty values are skipped. This keeps the
    project free of an extra dependency for a single setting (``MNE_DATA``).
    """
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if value and key not in os.environ:
            os.environ[key] = value


def data_path() -> Path:
    """Return the folder for downloaded datasets.

    ``MNE_DATA`` (environment variable or ``.env`` file) wins, otherwise MNE's
    default ``~/mne_data`` is used. The folder is created if necessary.
    """
    load_dotenv()
    path = Path(os.environ.get("MNE_DATA") or Path.home() / "mne_data").expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def package_versions() -> dict[str, str]:
    """Return the installed versions of the tracked packages."""
    versions = {"python": platform.python_version()}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def git_revision() -> str:
    """Return the current Git commit hash, marked ``-dirty`` if files changed."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def run_metadata(*, dataset: str, mode: str, seed: int, n_jobs: int) -> dict[str, Any]:
    """Collect the metadata stored in ``summary.json`` (FR-17)."""
    return {
        "dataset": dataset,
        "mode": mode,
        "seed": seed,
        "n_jobs": n_jobs,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_revision": git_revision(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_count": os.cpu_count(),
        "command": " ".join(sys.argv),
        "packages": package_versions(),
    }


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Measure wall-clock time; the result is in ``timing["seconds"]``."""
    timing: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield timing
    finally:
        timing["seconds"] = round(time.perf_counter() - start, 1)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Cannot serialise {type(obj).__name__}")


def write_json(path: str | Path, data: Any) -> Path:
    """Write pretty-printed JSON (UTF-8) and create parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False, default=_json_default)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    """Read a JSON file written by :func:`write_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
