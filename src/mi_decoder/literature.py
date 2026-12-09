"""Put our results next to published numbers for the same public datasets.

The published values live in ``configs/published.yaml``, each with its source,
the place in the paper it was read from, the run of ours that follows the
closest protocol and the differences that remain. This module only looks
numbers up and arranges them; it never types a result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from mi_decoder import plots
from mi_decoder.config import REPO_ROOT
from mi_decoder.utils import read_json

PUBLISHED = REPO_ROOT / "configs" / "published.yaml"
REQUIRED = {
    "id",
    "dataset",
    "evaluation",
    "model",
    "metric",
    "source",
    "where",
    "ours",
    "differences",
}


def load_published(path: str | Path = PUBLISHED) -> list[dict[str, Any]]:
    """Read and check the published values.

    An entry gives either ``value`` or ``per_subject`` (then the mean over the
    listed subjects is used, so the arithmetic is visible in the file).

    Raises
    ------
    ValueError
        If a key is missing or a value is not a fraction between 0 and 1.
    """
    entries = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["entries"]
    for entry in entries:
        missing = REQUIRED - set(entry)
        if missing:
            raise ValueError(f"{entry.get('id', '?')}: missing keys {sorted(missing)}")
        if ("value" in entry) == ("per_subject" in entry):
            raise ValueError(f"{entry['id']}: give either value or per_subject")
        if "per_subject" in entry:
            entry["value"] = float(np.mean(entry["per_subject"]))
        if not 0 < entry["value"] <= 1:
            raise ValueError(f"{entry['id']}: value must be a fraction, got {entry['value']}")
    return entries


def our_value(results_dir: Path, run: str, model: str, metric: str) -> tuple[float, int] | None:
    """Mean of one metric over subjects and the number of subjects, or ``None`` if not run."""
    path = results_dir / run / "summary.json"
    if not path.is_file():
        return None
    summary = read_json(path)
    if model not in summary["metrics"]:
        return None
    return summary["metrics"][model][metric]["mean"], summary["n_subjects"]


def compare(results_dir: Path, path: str | Path = PUBLISHED) -> pd.DataFrame:
    """One row per published value with our matching number and the difference.

    Parameters
    ----------
    results_dir : Path
        The ``results`` folder.
    path : str | Path
        The YAML file with the published values.

    Returns
    -------
    DataFrame
        Columns ``id, dataset, evaluation, model, metric, published, ours,
        n_subjects, difference, our_run, our_model, source, where, differences``.
    """
    rows = []
    for entry in load_published(path):
        ours = our_value(results_dir, entry["ours"]["run"], entry["ours"]["model"], entry["metric"])
        rows.append(
            {
                "id": entry["id"],
                "dataset": entry["dataset"],
                "evaluation": entry["evaluation"],
                "model": entry["model"],
                "metric": entry["metric"],
                "published": entry["value"],
                "ours": ours[0] if ours else np.nan,
                "n_subjects": ours[1] if ours else np.nan,
                "difference": ours[0] - entry["value"] if ours else np.nan,
                "our_run": entry["ours"]["run"],
                "our_model": entry["ours"]["model"],
                "source": entry["source"],
                "where": entry["where"],
                "differences": entry["differences"],
            }
        )
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    """Render the comparison as a Markdown table (English, for the README)."""
    lines = [
        "| Dataset | Evaluation | Published model | Metric | Published "
        "| Ours (run, model, n) | Δ |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        ours = (
            "not run yet"
            if np.isnan(r.ours)
            else f"{r.ours:.3f} (`{r.our_run}`, {r.our_model}, n = {int(r.n_subjects)})"
        )
        delta = "" if np.isnan(r.difference) else f"{r.difference:+.3f}"
        lines.append(
            f"| {r.dataset} | {r.evaluation} | {r.model} | {r.metric} | {r.published:.3f} "
            f"| {ours} | {delta} |"
        )
    return "\n".join(lines) + "\n"


def write_comparison(results_dir: Path, path: str | Path = PUBLISHED) -> pd.DataFrame:
    """Write ``literature_comparison.csv``, ``.md`` and ``figures/literature_comparison.png``."""
    table = compare(results_dir, path)
    table.to_csv(results_dir / "literature_comparison.csv", index=False, float_format="%.4f")
    sources = "\n".join(
        f"- **{r.id}**: {r.source}. Read in: {r.where}. Differences: {r.differences}."
        for r in table.itertuples()
    )
    (results_dir / "literature_comparison.md").write_text(
        to_markdown(table) + "\nSources and remaining protocol differences:\n\n" + sources + "\n",
        encoding="utf-8",
    )
    plots.plot_literature(table, results_dir / "figures" / "literature_comparison.png")
    return table
