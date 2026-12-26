"""Step-15: fast CSP + LDA, permutation null, and the summaries over seeds."""

from dataclasses import replace
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
from conftest import make_mi_arrays
from sklearn.model_selection import (
    LeaveOneGroupOut,
    PredefinedSplit,
    StratifiedKFold,
    permutation_test_score,
)

from mi_decoder import stability
from mi_decoder.models import make_lda_pipeline


def _average_referenced(strength: float, n_per_class: int = 20, seed: int = 0):
    X, y, _ = make_mi_arrays(n_per_class=n_per_class, strength=strength, seed=seed)
    X = X[:-3] * 1e-6  # volts; dropping trials makes the classes unequal (prior ≠ 0.5)
    return X - X.mean(axis=1, keepdims=True), y[:-3]


@pytest.mark.parametrize("strength", [1.0, 1.4, 3.0])
def test_fast_csp_lda_equals_the_mne_pipeline(strength):
    X, y = _average_referenced(strength)
    covs = stability.trial_covariances(X)
    split = stability.fold_masks(StratifiedKFold(5, shuffle=True, random_state=1))
    for labels in stability.shuffled_labels(y, 3, seed=0):
        masks = split(labels)
        fast = stability.csp_lda_correct(covs, np.tile(labels, (5, 1)), masks, X.shape[2])
        for mask, correct in zip(masks, fast, strict=True):
            model = make_lda_pipeline(4, None, rank=X.shape[1] - 1)
            predicted = model.fit(X[~mask], labels[~mask]).predict(X[mask])
            np.testing.assert_array_equal(correct[mask], predicted == labels[mask])


def test_repeats_scikit_learns_permutation_test():
    X, y = _average_referenced(1.4)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    model = make_lda_pipeline(4, None, rank=X.shape[1] - 1)
    score, null, _ = permutation_test_score(
        model, X, y, cv=cv, n_permutations=8, random_state=42, scoring="accuracy"
    )
    labels = stability.shuffled_labels(y, 8, seed=42)
    split = stability.fold_masks(cv)
    ours = stability.cv_accuracy(stability.trial_covariances(X), labels, split, X.shape[2], 4)
    np.testing.assert_allclose(ours.mean(axis=1), [score, *null], atol=1e-12)


def test_test_trials_do_not_influence_the_model():
    X, y = _average_referenced(3.0)
    test = np.arange(len(y)) < 8
    covs = stability.trial_covariances(X)
    args = (y[np.newaxis], test[np.newaxis], X.shape[2])
    before = stability.csp_lda_correct(covs, *args)
    changed = covs.copy()
    changed[0] = changed[1] * 50  # a wild test trial may only change its own prediction
    after = stability.csp_lda_correct(changed, *args)
    np.testing.assert_array_equal(before[0, 1:], after[0, 1:])


def test_shuffles_within_runs_keep_every_run_balanced():
    y = np.tile([0, 1, 1], 6)
    runs = np.repeat([0, 1, 2], 6)
    labels = stability.shuffled_labels(y, 20, seed=0, groups=runs)
    np.testing.assert_array_equal(labels[0], y)
    assert len(np.unique(labels, axis=0)) > 10
    for run in range(3):
        np.testing.assert_array_equal(labels[:, runs == run].sum(axis=1), 4)


def test_pvalue_counts_ties_despite_rounding():
    assert stability.permutation_pvalue(0.7, np.array([0.7 - 1e-15, 0.2, 0.3])) == 0.5
    assert stability.permutation_pvalue(0.9, np.zeros(99)) == 0.01


def test_random_folds_change_with_every_call_and_are_independent_of_the_labels():
    y = np.tile([0, 1], 20)
    split = stability.fold_masks(stability.random_folds(5, seed=42))
    first, second = split(y), split(y)
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(first.sum(axis=0), 1)  # every trial is tested once
    same_seed = StratifiedKFold(5, shuffle=True, random_state=np.random.RandomState(42))
    assert not np.array_equal(first, stability.fold_masks(same_seed)(y))


def test_shared_null_keeps_the_error_rate_for_every_seed():
    """Without class information about 5 % of the tests may be significant, for any seed."""
    rng = np.random.default_rng(0)
    pvalues = []
    for subject in range(60):
        X, _, _ = make_mi_arrays(n_per_class=12, n_channels=5, n_times=60, seed=subject)
        X = X - X.mean(axis=1, keepdims=True)
        y = rng.permutation(np.repeat([0, 1], 12))
        covs = stability.trial_covariances(X)
        labels = stability.shuffled_labels(y, 99, seed=42)
        split = stability.fold_masks(stability.random_folds(4, seed=42))
        null = stability.cv_accuracy(covs, labels[1:], split, 60, 4).mean(axis=1)
        for seed in (43, 44, 45):
            folds = stability.fold_masks(StratifiedKFold(4, shuffle=True, random_state=seed))
            score = stability.cv_accuracy(covs, labels[:1], folds, 60, 4).mean()
            pvalues.append(stability.permutation_pvalue(score, null))
    assert np.mean(np.array(pvalues) < 0.05) < 0.12
    assert 0.4 < np.mean(pvalues) < 0.7


def test_run_index_follows_the_concatenation(raw_factory):
    raws = [raw_factory(n_trials_per_class=n, seed=n) for n in (2, 3, 4)]
    raw = mne.concatenate_raws(raws, verbose="error")
    events, ids = mne.events_from_annotations(raw, verbose="error")
    epochs = mne.Epochs(raw, events, ids, tmin=0, tmax=1, baseline=None, verbose="error")
    index = stability.run_index(raw, epochs)
    np.testing.assert_array_equal(np.bincount(index), [4, 6, 8])
    n_splits = LeaveOneGroupOut().get_n_splits(groups=index)
    assert n_splits == 3


def _tests_table() -> pd.DataFrame:
    # subject 1: always significant, 2: in one of two seeds, 3: never
    pvalues = {(1, 43): 0.01, (1, 44): 0.01, (2, 43): 0.04, (2, 44): 0.06, (3, 43): 0.5, (3, 44): 1}
    rows = [
        {"subject": s, "scheme": "kfold", "seed": seed, "accuracy": 0.9 - s / 10, "pvalue": p}
        for (s, seed), p in pvalues.items()
    ]
    return pd.DataFrame(rows)


def test_seed_summary_counts_always_sometimes_never():
    table = _tests_table()
    table.loc[table["seed"] == 44, "accuracy"] += 0.01
    summary, counts = stability.seed_summary(table, "kfold", {1, 2}, alpha=0.05)
    assert counts.to_dict() == {1: 2, 2: 1, 3: 0}
    assert summary["subjects"] == {"always": 1, "sometimes": 1, "never": 1}
    assert summary["reference_subjects"] == {"always": 1, "sometimes": 1, "never": 0}
    assert summary["per_seed"]["n_kept"] == {"mean": 1.5, "min": 1, "max": 2}
    assert summary["per_seed"]["n_new"]["max"] == 0
    assert summary["accuracy"]["spearman_between_seeds"] == pytest.approx(1.0)


def test_overlap_and_run_agreement():
    assert stability.overlap({1, 2, 5}, {1, 2, 3}) == {
        "n_significant": 3,
        "n_kept": 2,
        "n_lost": 1,
        "n_new": 1,
    }
    same = pd.DataFrame({0: [0.5, 0.6, 0.9], 1: [0.5, 0.6, 0.9]})
    assert stability.run_agreement(same)["reliability_of_mean"] == pytest.approx(1.0)


def test_predefined_split_gives_one_mask():
    split = stability.fold_masks(PredefinedSplit([-1, -1, 0, 0]))
    np.testing.assert_array_equal(split(np.array([0, 1, 0, 1])), [[False, False, True, True]])


@pytest.mark.parametrize(
    ("change", "message"),
    [({"n_new_seeds": 1}, "at least 2"), ({"n_permutations_full": 10}, "main run")],
)
def test_invalid_stability_config_is_rejected(tmp_path: Path, change, message):
    import yaml

    from mi_decoder.config import DEFAULT_CONFIG, load_config

    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["stability"].update(change)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_run_stability_needs_the_main_run(cfg, tmp_path):
    with pytest.raises(FileNotFoundError, match="run"):
        stability.run_stability(replace(cfg, results_dir=tmp_path), "physionet", "quick")


@pytest.mark.data
@pytest.mark.slow
def test_run_stability_on_two_physionet_subjects(cfg, tmp_path):
    physionet = replace(cfg.dataset("physionet"), quick_subjects=(1, 2))
    small = replace(
        cfg,
        datasets={**cfg.datasets, "physionet": physionet},
        stability=replace(cfg.stability, n_new_seeds=3, n_permutations_quick=40),
    )
    summary = stability.run_stability(small, "physionet", "quick", n_jobs=1, output_dir=tmp_path)
    assert summary["n_subjects"] == 2
    # Accuracy and p-value of the committed main run, subject by subject.
    check = summary["reproduces_main_run"]
    assert check["n_subjects_compared"] == 2
    assert check["accuracy_identical"]
    assert summary["reseeded"]["kfold"]["n_seeds"] == 3
    assert set(summary["single"]) == {"main_run_repeated", "leave_one_run_out"}
    tests = pd.read_csv(tmp_path / "tests.csv")
    assert tests["pvalue"].between(0, 1).all()
    assert (tmp_path / "per_subject.csv").is_file()
    assert (tmp_path / "figures" / "kfold.png").is_file()
