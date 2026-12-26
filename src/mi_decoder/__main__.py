"""Command-line interface.

Examples
--------
Reproduce everything for dataset A in a few minutes::

    python -m mi_decoder run --dataset physionet --mode quick

All subjects (the numbers in the README)::

    python -m mi_decoder run --dataset physionet --mode full

Leave-one-subject-out: train on all other people, test on an unseen one::

    python -m mi_decoder loso --dataset physionet --mode full

Pre-processing variants and Riemannian models on the same folds as ``run``::

    python -m mi_decoder variants --dataset bnci2014_001 --mode full

Do the same subjects stay above chance with other folds and seeds? (needs ``run`` first)::

    python -m mi_decoder stability --dataset physionet --mode full

Only the plausibility check against the official MNE example::

    python -m mi_decoder reference
"""

from __future__ import annotations

import argparse
import json
import sys

from mi_decoder.config import MODES, load_config
from mi_decoder.cross_subject import run_loso
from mi_decoder.data import download
from mi_decoder.demo import run_demo
from mi_decoder.idle import run_idle
from mi_decoder.literature import to_markdown, write_comparison
from mi_decoder.online import run_online
from mi_decoder.pipeline import run_dataset
from mi_decoder.reference import run_reference_check
from mi_decoder.stability import run_stability
from mi_decoder.utils import setup_logging
from mi_decoder.variants import run_variants


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mi_decoder", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="YAML file (default: configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="evaluate all models and write results/<dataset>/<mode>/")
    loso = sub.add_parser("loso", help="leave-one-subject-out, results/<dataset>/loso-<mode>/")
    for command in (run, loso):
        command.add_argument("--dataset", default="physionet", help="physionet or bnci2014_001")
        command.add_argument("--mode", default="quick", choices=MODES)
        command.add_argument("--n-jobs", type=int, default=None, help="parallel workers")
        command.add_argument("--no-eegnet", action="store_true", help="skip EEGNet")
    loso.add_argument("--protocol", default=None, help="literature protocol, e.g. wang2020")

    variants = sub.add_parser(
        "variants", help="pre-processing variants and Riemannian models, same folds as run"
    )
    variants.add_argument("--dataset", default="physionet", help="physionet or bnci2014_001")
    variants.add_argument("--mode", default="quick", choices=MODES)
    variants.add_argument("--n-jobs", type=int, default=None, help="parallel subjects")

    stability = sub.add_parser(
        "stability", help="per-subject significance with other folds, shuffles and data splits"
    )
    stability.add_argument("--dataset", default="physionet", help="physionet or bnci2014_001")
    stability.add_argument("--mode", default="quick", choices=MODES)
    stability.add_argument("--n-jobs", type=int, default=None, help="parallel subjects")

    fetch = sub.add_parser("download", help="only download the raw data")
    fetch.add_argument("--dataset", default="physionet")
    fetch.add_argument("--mode", default="quick", choices=MODES)

    sub.add_parser("reference", help="reproduce the official MNE CSP example (Gate 1)")
    sub.add_parser("compare", help="our results next to published ones (configs/published.yaml)")

    online = sub.add_parser(
        "online", help="pseudo-online replay: latency, accuracy over time, drift"
    )
    online.add_argument("--mode", default="quick", choices=MODES)
    online.add_argument("--n-jobs", type=int, default=None, help="parallel subjects")
    online.add_argument("--realtime", action="store_true", help="pace the replay in real time")

    idle = sub.add_parser("idle", help="idle detection: rest-vs-control gate in the replay")
    idle.add_argument("--mode", default="quick", choices=MODES)
    idle.add_argument("--n-jobs", type=int, default=None, help="parallel subjects")

    demo = sub.add_parser("demo", help="closed-loop demo video (replayed EEG moves a ball)")
    demo.add_argument("--realtime", action="store_true", help="pace the replay in real time")
    return parser


def _print_summary(summary: dict) -> None:
    for model, metrics in summary["metrics"].items():
        acc = metrics["accuracy"]
        group = summary["group_vs_chance"][model]
        print(
            f"{model:10s} accuracy {acc['mean']:.3f} ± {acc['sd']:.3f} "
            f"(median {acc['median']:.3f}), Wilcoxon vs 0.5: p = {group['pvalue']:.2g}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = _parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)

    if args.command == "reference":
        result = run_reference_check(cfg.reference)
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.passed else 1

    if args.command == "compare":
        table = write_comparison(cfg.results_dir)
        print(to_markdown(table))
        return 0

    if args.command == "online":
        summary = run_online(cfg, args.mode, n_jobs=args.n_jobs, realtime=args.realtime)
        print(
            json.dumps(
                {k: summary[k] for k in ("online_accuracy", "latency_ms", "drift")}, indent=2
            )
        )
        return 0

    if args.command == "idle":
        summary = run_idle(cfg, args.mode, n_jobs=args.n_jobs)
        print(json.dumps(summary["default_operating_point"], indent=2))
        return 0

    if args.command == "demo":
        print(json.dumps(run_demo(cfg, realtime=args.realtime), indent=2))
        return 0

    if args.command == "variants":
        summary = run_variants(cfg, args.dataset, args.mode, n_jobs=args.n_jobs)
        for variant, models in summary["metrics"].items():
            print(
                f"{variant:13s} "
                + "  ".join(f"{m} {v['accuracy']['mean']:.3f}" for m, v in models.items())
            )
        print(json.dumps(summary["reproduces_main_run"], indent=2))
        return 0

    if args.command == "stability":
        summary = run_stability(cfg, args.dataset, args.mode, n_jobs=args.n_jobs)
        print(f"main run: {summary['reference']['n_significant']} of {summary['n_subjects']}")
        for scheme, result in summary["reseeded"].items():
            print(f"{scheme:18s} {json.dumps(result['per_seed'])}")
            print(f"{'':18s} main run's subjects: {json.dumps(result['reference_subjects'])}")
        for scheme, result in summary["single"].items():
            print(f"{scheme:18s} {json.dumps(result)}")
        print(json.dumps(summary["reproduces_main_run"], indent=2))
        return 0

    dataset = cfg.dataset(args.dataset)
    if args.command == "download":
        download(dataset, dataset.subjects(args.mode))
        return 0

    options = {"eegnet": False if args.no_eegnet else None, "n_jobs": args.n_jobs}
    if args.command == "loso":
        summary = run_loso(cfg, args.dataset, args.mode, protocol=args.protocol, **options)
    else:
        summary = run_dataset(cfg, args.dataset, args.mode, **options)
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
