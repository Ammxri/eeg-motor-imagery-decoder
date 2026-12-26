"""Per-subject significance under other folds, other label shuffles and other data.

The main run tests every subject once: one fold seed, one set of label
permutations. A reader asked whether the same people stay above chance when the
seed changes (step-15). Three checks, all with CSP + LDA, the model behind the
per-subject test of ``python -m mi_decoder run``:

1. **New folds** (``kfold``): the same trials, shuffled into folds with new seeds.
2. **New permutations** (``permutation_draw``): the main run's accuracy against
   separate sets of label shuffles.
3. **Other data**: new folds only reshuffle the same trials, so they say nothing
   about a new recording. Dataset A: train on two runs, test on the third
   (``leave_one_run_out``). Dataset B: swap the days (``day2_to_day1``) and
   cross-validate each day alone (``kfold_day1``, ``kfold_day2``).

One null distribution serves all fold seeds: every draw shuffles the labels *and*
draws new stratified folds. If the labels carry no information, the true labels
with folds from any random seed are just another such draw, so the share of draws
that score at least as well is a valid p-value for every seed.

Speed. The check needs about a million CSP fits. CSP and its log-power features only
depend on the trials' covariance matrices, so these are computed once per subject
and :func:`csp_lda_correct` solves hundreds of folds in one batch. The result is
the same as MNE's CSP followed by scikit-learn's LDA; :func:`run_stability` checks
accuracy and p-value of every subject against the main run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import linalg, stats
from sklearn.model_selection import BaseCrossValidator, LeaveOneGroupOut, StratifiedKFold
from threadpoolctl import threadpool_limits

from mi_decoder import plots
from mi_decoder.config import Config
from mi_decoder.data import check_recording, download, load_subject
from mi_decoder.evaluation import make_outer_cv
from mi_decoder.pipeline import stack_sessions
from mi_decoder.preprocessing import preprocess
from mi_decoder.utils import get_logger, run_metadata, setup_logging, timer, write_json

log = get_logger("stability")

#: Folds solved in one batch; small enough to stay in the CPU cache.
BATCH = 40
#: Two accuracies closer than this are equal (fold means differ by rounding errors).
TOLERANCE = 1e-9

#: Splits labels into boolean test masks: ``(n_epochs,)`` → ``(n_folds, n_epochs)``.
Splitter = Callable[[np.ndarray], np.ndarray]


def trial_covariances(X: np.ndarray) -> np.ndarray:
    """Spatial covariance of every trial, without the direction the reference removed.

    After the average reference the channels sum to zero, so every covariance has
    rank C − 1. An orthonormal basis of the remaining C − 1 directions makes the
    matrices invertible and leaves all filter outputs unchanged.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, C, T)
        Average-referenced epochs in volts.

    Returns
    -------
    ndarray, shape (n_epochs, C - 1, C - 1)
        Covariances in µV².
    """
    basis = linalg.null_space(np.ones((1, X.shape[1])))
    Z = np.einsum("cr,nct->nrt", basis, X * 1e6)
    return Z @ Z.transpose(0, 2, 1) / X.shape[2]


def csp_lda_correct(
    covs: np.ndarray, labels: np.ndarray, test: np.ndarray, n_times: int, n_components: int = 4
) -> np.ndarray:
    """Fit CSP + LDA for many (labels, fold) pairs at once and mark the correct trials.

    Parameters
    ----------
    covs : ndarray, shape (n_epochs, r, r)
        Trial covariances from :func:`trial_covariances`.
    labels : ndarray, shape (n_fits, n_epochs)
        Labels 0/1 of every fit (true or shuffled).
    test : ndarray of bool, shape (n_fits, n_epochs)
        ``True`` for test trials; the other trials train the model.
    n_times : int
        Samples per trial. MNE divides the covariance of a class by N − 1, not N,
        with N = trials × samples; this slightly shifts the order of the filters.
    n_components : int
        Number of CSP filters.

    Returns
    -------
    ndarray of bool, shape (n_fits, n_epochs)
        Prediction equals label (only meaningful where ``test`` is true).
    """
    n, r, _ = covs.shape
    flat = covs.reshape(n, r * r)
    train = [(~test & (labels == k)).astype(float) for k in (0, 1)]
    counts = [t.sum(axis=1, keepdims=True) for t in train]
    sigma_0, sigma_1 = (
        (t * n_times / (c * n_times - 1) @ flat).reshape(-1, r, r)
        for t, c in zip(train, counts, strict=True)
    )

    # CSP: Σ_0 w = λ (Σ_0 + Σ_1) w, whitened with the Cholesky factor of the sum.
    inverse = np.linalg.inv(np.linalg.cholesky(sigma_0 + sigma_1))
    eigenvalues, U = np.linalg.eigh(inverse @ sigma_0 @ inverse.transpose(0, 2, 1))
    best = np.argsort(-np.abs(eigenvalues - 0.5), axis=1)[:, :n_components]
    W = inverse.transpose(0, 2, 1) @ np.take_along_axis(U, best[:, np.newaxis, :], axis=2)

    # Features: log of the mean power wᵀ C_i w = Σ_jk (C_i)_jk w_j w_k of every filter output.
    # The matrices are symmetric: the upper triangle with doubled off-diagonal is enough.
    j, k = np.triu_indices(r)
    products = (W[:, j] * W[:, k] * np.where(j == k, 1.0, 2.0)[:, np.newaxis]).transpose(0, 2, 1)
    power = products.reshape(-1, len(j)) @ covs[:, j, k].T
    features = np.log(power).reshape(len(W), -1, n).transpose(0, 2, 1)

    # LDA: common covariance of both classes, prior = share in the training trials.
    means = [np.einsum("bn,bnm->bm", t / c, features) for t, c in zip(train, counts, strict=True)]
    centred = features - np.where(
        labels[..., np.newaxis] == 1, means[1][:, None], means[0][:, None]
    )
    weight = (train[0] + train[1])[..., np.newaxis]
    pooled = (centred * weight).transpose(0, 2, 1) @ centred
    pooled /= (counts[0] + counts[1])[..., np.newaxis]  # as scikit-learn: divided by n
    w = np.linalg.solve(pooled, (means[1] - means[0])[..., np.newaxis])[..., 0]
    offset = -0.5 * np.sum(w * (means[0] + means[1]), axis=1) + np.log(counts[1] / counts[0])[:, 0]
    scores = np.einsum("bnm,bm->bn", features, w) + offset[:, np.newaxis]
    return (scores > 0) == (labels == 1)


def fold_masks(cv: BaseCrossValidator, groups: np.ndarray | None = None) -> Splitter:
    """Turn a scikit-learn splitter into a function that returns test masks."""

    def split(y: np.ndarray) -> np.ndarray:
        folds = [test for _, test in cv.split(np.zeros(len(y)), y, groups)]
        masks = np.zeros((len(folds), len(y)), dtype=bool)
        for mask, test in zip(masks, folds, strict=True):
            mask[test] = True
        return masks

    return split


def random_folds(n_folds: int, seed: int) -> StratifiedKFold:
    """Return stratified folds that are drawn anew at every call of ``split``.

    The generator is seeded with ``[seed, 1]``. With ``seed`` alone it would repeat the
    random numbers of :func:`shuffled_labels`, and labels and folds would be linked.
    """
    generator = np.random.RandomState([seed, 1])  # noqa: NPY002 (needed by scikit-learn)
    return StratifiedKFold(n_folds, shuffle=True, random_state=generator)


def cv_accuracy(
    covs: np.ndarray, labels: np.ndarray, split: Splitter, n_times: int, n_components: int
) -> np.ndarray:
    """Accuracy per fold for every row of labels.

    Returns
    -------
    ndarray, shape (n_labelings, n_folds)
        The mean over axis 1 is the cross-validated accuracy.
    """
    masks = np.stack([split(y) for y in labels])
    n_folds = masks.shape[1]
    test = masks.reshape(-1, labels.shape[1])
    repeated = np.repeat(labels, n_folds, axis=0)
    correct = np.concatenate(
        [
            csp_lda_correct(
                covs, repeated[i : i + BATCH], test[i : i + BATCH], n_times, n_components
            )
            for i in range(0, len(test), BATCH)
        ]
    )
    return ((correct & test).sum(axis=1) / test.sum(axis=1)).reshape(-1, n_folds)


def shuffled_labels(
    y: np.ndarray, n_permutations: int, seed: int, groups: np.ndarray | None = None
) -> np.ndarray:
    """Stack the true labels (row 0) and ``n_permutations`` shuffles.

    Uses the same random numbers as scikit-learn's ``permutation_test_score``, so
    the first shuffles are those of the main run. With ``groups`` (runs) labels are
    only exchanged within a group.
    """
    rng = np.random.RandomState(seed)  # noqa: NPY002 (scikit-learn's generator)
    rows = [y]
    for _ in range(n_permutations):
        index = np.arange(len(y))
        if groups is None:
            index = rng.permutation(len(y))
        else:
            for group in np.unique(groups):
                members = groups == group
                index[members] = rng.permutation(index[members])
        rows.append(y[index])
    return np.stack(rows)


def permutation_pvalue(score: float, null: np.ndarray) -> float:
    """Share of the null distribution that scores at least as well: (k + 1) / (n + 1)."""
    return float((np.sum(null >= score - TOLERANCE) + 1) / (len(null) + 1))


def run_index(raw: mne.io.BaseRaw, epochs: mne.Epochs) -> np.ndarray:
    """Return the run (0, 1, …) of a concatenated recording that every epoch is from."""
    edges = mne.events_from_annotations(
        raw, event_id={"EDGE boundary": 1}, regexp=None, verbose="error"
    )[0]
    return np.searchsorted(np.sort(edges[:, 0]), epochs.events[:, 0], side="right")


@dataclass
class StabilityOutcome:
    """All tests of one subject (or the reason it was excluded)."""

    subject: int
    excluded: str | None = None
    rows: list[dict[str, Any]] = field(default_factory=list)
    run_accuracy: list[float] = field(default_factory=list)

    def add(self, scheme: str, seed: int, score: float, null: np.ndarray) -> None:
        """Store accuracy and p-value of one test."""
        self.rows.append(
            {
                "subject": self.subject,
                "scheme": scheme,
                "seed": seed,
                "accuracy": float(score),
                "pvalue": permutation_pvalue(score, null),
            }
        )


@threadpool_limits.wrap(limits=1)  # small matrices: more BLAS threads only slow each other down
def process_subject_stability(
    cfg: Config, dataset_name: str, subject: int, mode: str
) -> StabilityOutcome:
    """Run all three checks for one subject.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    subject : int
        Subject ID.
    mode : {"quick", "full"}
        Decides the number of permutations.

    Returns
    -------
    StabilityOutcome
        One row per scheme and seed, or ``excluded`` with the reason.
    """
    setup_logging()  # worker processes start without handlers
    mne.set_log_level("WARNING")
    dataset, evaluation = cfg.dataset(dataset_name), cfg.evaluation
    try:
        recording = load_subject(dataset, subject)
    except Exception as exc:  # noqa: BLE001 - every failure is reported, none hidden
        return StabilityOutcome(subject, excluded=f"loading failed: {exc}")
    problems = check_recording(recording, dataset)
    if problems:
        return StabilityOutcome(subject, excluded="; ".join(problems))
    epochs = {
        name: preprocess(raw, cfg.preprocessing, dataset.event_map)
        for name, raw in recording.sessions.items()
    }
    X, y, sessions = stack_sessions(epochs, dataset.classification_window)
    if min(np.sum(y == 0), np.sum(y == 1)) < dataset.min_trials_per_class:
        return StabilityOutcome(subject, excluded="too few trials after epoching")

    outcome = StabilityOutcome(subject)
    covs, size = trial_covariances(X), (X.shape[2], cfg.csp.n_components)
    seed, n_perm = evaluation.random_state, cfg.stability.n_permutations(mode)
    n_main = evaluation.n_permutations(mode)

    def reseeded(name: str, trials: np.ndarray) -> np.ndarray:
        """Test the true labels with every new fold seed against one null distribution."""
        labels = shuffled_labels(y[trials], n_perm, seed)
        folds = fold_masks(random_folds(evaluation.outer_folds, seed))
        null = cv_accuracy(covs[trials], labels[1:], folds, *size).mean(axis=1)
        for new_seed in range(seed + 1, seed + 1 + cfg.stability.n_new_seeds):
            folds = StratifiedKFold(evaluation.outer_folds, shuffle=True, random_state=new_seed)
            score = cv_accuracy(covs[trials], labels[:1], fold_masks(folds), *size).mean()
            outcome.add(name, new_seed, score, null)
        return null

    def once(name: str, split: Splitter, labels: np.ndarray) -> np.ndarray:
        """Test one fixed split."""
        folds = cv_accuracy(covs, labels, split, *size)
        scores = folds.mean(axis=1)
        outcome.add(name, seed, scores[0], scores[1:])
        return folds

    labels = shuffled_labels(y, n_perm, seed)
    main_split = fold_masks(make_outer_cv(dataset, evaluation, sessions))
    if dataset.evaluation == "cv":
        score = once("main_run_repeated", main_split, labels[: n_main + 1])[0].mean()
        null = reseeded("kfold", np.arange(len(y)))
        runs = run_index(next(iter(recording.sessions.values())), next(iter(epochs.values())))
        within = shuffled_labels(y, n_perm, seed, groups=runs)
        by_run = once("leave_one_run_out", fold_masks(LeaveOneGroupOut(), runs), within)
        outcome.run_accuracy = by_run[0].tolist()
    else:
        scores = cv_accuracy(covs, labels, main_split, *size).mean(axis=1)
        score, null = scores[0], scores[1:]
        outcome.add("main_run_repeated", seed, score, null[:n_main])
        once("day2_to_day1", fold_masks(make_outer_cv(dataset, evaluation, 1 - sessions)), labels)
        for day in (0, 1):
            reseeded(f"kfold_day{day + 1}", np.flatnonzero(sessions == day))
    for i in range(n_perm // n_main):
        outcome.add("permutation_draw", i, score, null[i * n_main : (i + 1) * n_main])
    log.info("%s S%03d: accuracy %.3f", dataset_name, subject, score)
    return outcome


def reproduction_check(tests: pd.DataFrame, main: pd.DataFrame) -> dict[str, Any]:
    """Compare accuracy and p-value of the repeated main run with the committed table."""
    ours = tests.query("scheme == 'main_run_repeated'").set_index("subject")
    common = ours.index.intersection(main.index)
    accuracy = (ours.loc[common, "accuracy"] - main.loc[common, "accuracy"]).abs()
    pvalue = (ours.loc[common, "pvalue"] - main.loc[common, "perm_pvalue"]).abs()
    return {
        "n_subjects_compared": int(len(common)),
        "max_abs_difference_accuracy": float(accuracy.max()),
        "max_abs_difference_pvalue": float(pvalue.max()),
        "n_pvalues_different": int((pvalue > 1e-4).sum()),
        "accuracy_identical": bool(len(common) == len(ours) and accuracy.max() < 1e-4),
    }


def overlap(significant: set[int], reference: set[int]) -> dict[str, int]:
    """Size of a set of significant subjects and how it changed against the reference."""
    return {
        "n_significant": len(significant),
        "n_kept": len(significant & reference),
        "n_lost": len(reference - significant),
        "n_new": len(significant - reference),
    }


def seed_summary(tests: pd.DataFrame, scheme: str, reference: set[int], alpha: float):
    """How the verdicts of one re-seeded scheme agree with the reference and each other.

    Returns
    -------
    summary : dict
        Subjects per seed, always / sometimes / never above chance, spread of accuracy.
    counts : Series
        Number of seeds with p < alpha, per subject.
    """
    rows = tests[tests["scheme"] == scheme]
    wide_p = rows.pivot(index="subject", columns="seed", values="pvalue")
    wide_acc = rows.pivot(index="subject", columns="seed", values="accuracy")
    significant = wide_p < alpha
    counts = significant.sum(axis=1)
    n_seeds = wide_p.shape[1]
    per_seed = pd.DataFrame(
        [overlap(set(significant.index[significant[s]]), reference) for s in significant.columns]
    )

    def classes(selection: pd.Series) -> dict[str, int]:
        return {
            "always": int((selection == n_seeds).sum()),
            "sometimes": int(((selection > 0) & (selection < n_seeds)).sum()),
            "never": int((selection == 0).sum()),
        }

    in_reference = counts.index.isin(reference)
    correlation = wide_acc.corr(method="spearman").to_numpy()
    summary = {
        "n_seeds": n_seeds,
        "per_seed": {
            key: {
                "mean": float(per_seed[key].mean()),
                "min": int(per_seed[key].min()),
                "max": int(per_seed[key].max()),
            }
            for key in per_seed.columns
        },
        "subjects": classes(counts),
        "reference_subjects": classes(counts[in_reference]),
        "other_subjects": classes(counts[~in_reference]),
        "accuracy": {
            "sd_over_seeds_median": float(wide_acc.std(axis=1, ddof=1).median()),
            "sd_over_seeds_max": float(wide_acc.std(axis=1, ddof=1).max()),
            "range_over_seeds_median": float(
                (wide_acc.max(axis=1) - wide_acc.min(axis=1)).median()
            ),
            "sd_between_subjects": float(wide_acc.mean(axis=1).std(ddof=1)),
            "spearman_between_seeds": float(correlation[np.triu_indices(n_seeds, 1)].mean()),
        },
    }
    return summary, counts


def run_agreement(run_accuracy: pd.DataFrame) -> dict[str, float]:
    """How well a subject's accuracy in one run predicts the accuracy in another run.

    The Spearman-Brown formula turns the mean correlation r between single runs into
    the reliability of the mean over k runs: k r / (1 + (k − 1) r).
    """
    k = run_accuracy.shape[1]
    r = float(run_accuracy.corr(method="pearson").to_numpy()[np.triu_indices(k, 1)].mean())
    return {"n_runs": k, "mean_correlation": r, "reliability_of_mean": k * r / (1 + (k - 1) * r)}


def single_test_summary(tests: pd.DataFrame, scheme: str, reference: set[int], alpha: float):
    """Significant subjects of a scheme with one test per subject, with and without FDR."""
    rows = tests[tests["scheme"] == scheme].set_index("subject")
    adjusted = pd.Series(stats.false_discovery_control(rows["pvalue"]), index=rows.index)
    return {
        "accuracy_mean": float(rows["accuracy"].mean()),
        **overlap(set(rows.index[rows["pvalue"] < alpha]), reference),
        "after_fdr": overlap(set(adjusted.index[adjusted < alpha]), reference),
    }


def run_stability(
    cfg: Config,
    dataset_name: str,
    mode: str,
    *,
    n_jobs: int | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Test all subjects again and write ``results/<dataset>/stability-<mode>/``.

    Parameters
    ----------
    cfg : Config
        Full configuration.
    dataset_name : str
        ``"physionet"`` or ``"bnci2014_001"``.
    mode : {"quick", "full"}
        Subject selection, as in ``run``. The main run of the same mode must exist:
        its significant subjects are the reference.
    n_jobs : int | None
        Parallel subjects; ``None`` follows ``cfg.n_jobs``.
    output_dir : Path | None
        Defaults to ``results/<dataset>/stability-<mode>``.

    Returns
    -------
    dict
        The content of ``summary.json``.
    """
    dataset, alpha = cfg.dataset(dataset_name), cfg.evaluation.alpha
    n_jobs = cfg.n_jobs if n_jobs is None else n_jobs
    out = output_dir or cfg.results_dir / dataset_name / f"stability-{mode}"
    main_file = cfg.results_dir / dataset_name / mode / "metrics_per_subject.csv"
    if not main_file.is_file():
        raise FileNotFoundError(f"{main_file} is missing; run `python -m mi_decoder run` first")
    main = pd.read_csv(main_file).query("model == 'csp_lda'").set_index("subject")
    subjects = dataset.subjects(mode)
    summary: dict[str, Any] = {
        "metadata": run_metadata(dataset=dataset_name, mode=mode, seed=cfg.seed, n_jobs=n_jobs)
    }
    summary["metadata"].update(
        model="csp_lda",
        alpha=alpha,
        n_permutations=cfg.stability.n_permutations(mode),
        settings=asdict(cfg.stability),
    )

    with timer() as total_time:
        download(dataset, subjects)
        outcomes = Parallel(n_jobs=n_jobs)(
            delayed(process_subject_stability)(cfg, dataset_name, s, mode) for s in subjects
        )
    valid = [o for o in outcomes if o.excluded is None]
    excluded = [{"subject": o.subject, "reason": o.excluded} for o in outcomes if o.excluded]
    for item in excluded:
        log.warning("Excluded subject %d: %s", item["subject"], item["reason"])
    if not valid:
        raise RuntimeError("No valid subject left")

    tests = pd.DataFrame([row for o in valid for row in o.rows])
    analysed = [o.subject for o in valid]
    reference = set(main.index[main["perm_pvalue"] < alpha]) & set(analysed)
    schemes = list(dict.fromkeys(tests["scheme"]))
    reseeded = [s for s in schemes if s.startswith("kfold")]
    single = [s for s in schemes if s not in ("permutation_draw", *reseeded)]

    per_subject = pd.DataFrame(
        {"accuracy_main": main["accuracy"], "pvalue_main": main["perm_pvalue"]}
    ).loc[analysed]
    summary.update(
        n_subjects=len(valid),
        excluded_subjects=excluded,
        reference={
            "n_significant": len(reference),
            "subjects": sorted(reference),
            "expected_by_chance": alpha * len(valid),
        },
        reproduces_main_run=reproduction_check(tests, main),
        reseeded={},
        single={s: single_test_summary(tests, s, reference, alpha) for s in single},
    )
    for scheme in ("permutation_draw", *reseeded):
        summary["reseeded"][scheme], counts = seed_summary(tests, scheme, reference, alpha)
        per_subject[f"n_significant_{scheme}"] = counts
    for scheme in single:
        rows = tests[tests["scheme"] == scheme].set_index("subject")
        per_subject[f"accuracy_{scheme}"] = rows["accuracy"]
        per_subject[f"pvalue_{scheme}"] = rows["pvalue"]
    if valid[0].run_accuracy:
        by_run = pd.DataFrame([o.run_accuracy for o in valid], index=analysed)
        summary["runs"] = run_agreement(by_run)
        for run in by_run:
            per_subject[f"accuracy_run{run + 1}"] = by_run[run]

    out.mkdir(parents=True, exist_ok=True)
    tests.to_csv(out / "tests.csv", index=False, float_format="%.4f")
    per_subject.to_csv(out / "per_subject.csv", float_format="%.4f")
    for scheme in reseeded:
        plots.plot_seed_stability(
            tests[tests["scheme"] == scheme], reference, alpha, out / "figures" / f"{scheme}.png"
        )
    summary["runtime_seconds"] = {"total": total_time["seconds"]}
    write_json(out / "summary.json", summary)
    log.info("Results written to %s", out)
    return summary
