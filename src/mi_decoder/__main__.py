"""Command-line interface.

Examples
--------
Reproduce everything for dataset A in a few minutes::

    python -m mi_decoder run --dataset physionet --mode quick

All subjects (the numbers in the README)::

    python -m mi_decoder run --dataset physionet --mode full

Only the plausibility check against the official MNE example::

    python -m mi_decoder reference
"""

from __future__ import annotations

import argparse
import json
import sys

from mi_decoder.config import MODES, load_config
from mi_decoder.data import download
from mi_decoder.pipeline import run_dataset
from mi_decoder.reference import run_reference_check
from mi_decoder.utils import setup_logging


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mi_decoder", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="YAML file (default: configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="evaluate all models and write results/<dataset>/<mode>/")
    run.add_argument("--dataset", default="physionet", help="physionet or bnci2014_001")
    run.add_argument("--mode", default="quick", choices=MODES)
    run.add_argument("--n-jobs", type=int, default=None, help="parallel subjects (default: config)")
    run.add_argument("--no-eegnet", action="store_true", help="skip EEGNet")

    fetch = sub.add_parser("download", help="only download the raw data")
    fetch.add_argument("--dataset", default="physionet")
    fetch.add_argument("--mode", default="quick", choices=MODES)

    sub.add_parser("reference", help="reproduce the official MNE CSP example (Gate 1)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = _parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)

    if args.command == "reference":
        result = run_reference_check(cfg.reference)
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.passed else 1

    dataset = cfg.dataset(args.dataset)
    if args.command == "download":
        download(dataset, dataset.subjects(args.mode))
        return 0

    summary = run_dataset(
        cfg,
        args.dataset,
        args.mode,
        eegnet=False if args.no_eegnet else None,
        n_jobs=args.n_jobs,
    )
    for model, metrics in summary["metrics"].items():
        acc = metrics["accuracy"]
        group = summary["group_vs_chance"][model]
        print(
            f"{model:8s} accuracy {acc['mean']:.3f} ± {acc['sd']:.3f} "
            f"(median {acc['median']:.3f}), Wilcoxon vs 0.5: p = {group['pvalue']:.2g}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
