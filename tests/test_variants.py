"""Step-14: Riemannian models, pre-processing variants and their statistics."""

from dataclasses import replace
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score

from mi_decoder import models, variants
from mi_decoder.config import DEFAULT_CONFIG, load_config
from mi_decoder.evaluation import holm


def test_outlier_trials_flags_only_the_large_trial():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 4, 100))
    X[7] *= 20
    flagged = variants.outlier_trials(X, n_mad=3.0)
    assert flagged.tolist() == [i == 7 for i in range(40)]


def test_outlier_trials_never_flags_identical_trials():
    X = np.ones((10, 2, 5))
    X[:, :, 0] = 0
    assert not variants.outlier_trials(X, 3.0).any()


def test_rejection_touches_training_trials_only(mi_arrays):
    X, y, _ = mi_arrays
    X = X.copy()
    X[3] *= 50
    flagged = variants.outlier_trials(X, 3.0)
    assert flagged[3]
    clf = variants.RejectTrainingOutliers(models.make_lda_pipeline(2, None), n_mad=3.0).fit(X, y)
    assert clf.n_rejected_ == flagged.sum()
    assert clf.predict(X).shape == y.shape  # every test trial still gets a prediction
    assert clf.decision_function(X).shape == y.shape


def test_notch_removes_the_mains_line(raw_factory):
    raw = raw_factory(n_channels=2, sfreq=250.0)
    t = raw.times
    raw._data[0] += 5e-5 * np.sin(2 * np.pi * 50 * t)  # one channel: the average reference keeps it
    cleaned = variants.notch_filter(raw, 50.0)
    peak_db, _, _ = variants.line_noise(raw, 50.0)
    after_db, _, _ = variants.line_noise(cleaned, 50.0)
    assert peak_db > 20
    assert after_db < 3
    assert raw._data.std() > cleaned._data.std()  # the input stays untouched


def test_filter_gain_shows_the_band_pass_already_suppresses_the_mains(cfg):
    assert variants.filter_gain_db(160.0, cfg.preprocessing, 60.0) < -40
    assert variants.filter_gain_db(160.0, cfg.preprocessing, 15.0) > -0.1


def _raw_with_blinks(seed=0, eog=True):
    """EEG with a blink source that is strongest at the front, plus EOG channels."""
    rng = np.random.default_rng(seed)
    sfreq, n_times = 100.0, 6000
    names = [f"EEG{i:02d}" for i in range(20)]
    blinks = np.zeros(n_times)
    for start in rng.integers(0, n_times - 40, 40):
        blinks[start : start + 40] += np.hanning(40)
    gains = np.linspace(1.0, 0.05, len(names))[:, None]
    eeg = rng.standard_normal((len(names), n_times)) * 1e-5 + gains * blinks * 2e-4
    data, types = eeg, ["eeg"] * len(names)
    if eog:
        data = np.vstack([eeg, blinks * 3e-4 + rng.standard_normal(n_times) * 1e-6])
        names = [*names, "EOG1"]
        types = [*types, "eog"]
    raw = mne.io.RawArray(data, mne.create_info(names, sfreq, types), verbose="error")
    return raw, gains, blinks


def _blink_share(raw: mne.io.BaseRaw, blinks: np.ndarray) -> float:
    eeg = raw.get_data(picks="eeg")
    return float(np.mean([abs(np.corrcoef(ch, blinks)[0, 1]) for ch in eeg]))


@pytest.mark.filterwarnings("ignore:FastICA did not converge")
def test_ica_removes_the_blink_component(cfg):
    raw, _, blinks = _raw_with_blinks()
    dataset = cfg.dataset("bnci2014_001")
    var = load_config().variants
    var = type(var)(
        **{
            **var.__dict__,
            "eog_channels": {**var.eog_channels, dataset.name: ["EOG1"]},
            "ica_n_components": 15,
        }
    )
    cleaned, n_excluded = variants.remove_eye_components({"s": raw}, dataset, var, seed=0)
    assert n_excluded >= 1
    assert _blink_share(cleaned["s"], blinks) < 0.5 * _blink_share(raw, blinks)


def test_eog_regression_fits_on_the_first_session_and_cleans_both(cfg):
    train, _, blinks_train = _raw_with_blinks(seed=0)
    test, _, blinks_test = _raw_with_blinks(seed=1)
    dataset = cfg.dataset("bnci2014_001")
    var = load_config().variants
    var = type(var)(
        **{**var.__dict__, "eog_channels": {**var.eog_channels, dataset.name: ["EOG1"]}}
    )
    cleaned = variants.regress_out_eog({"0train": train, "1test": test}, dataset, var)
    assert _blink_share(cleaned["0train"], blinks_train) < 0.3 * _blink_share(train, blinks_train)
    assert _blink_share(cleaned["1test"], blinks_test) < 0.3 * _blink_share(test, blinks_test)


def test_variant_names_depend_on_eog_electrodes(cfg):
    assert "eog_regression" not in cfg.variants.names("physionet")
    names = cfg.variants.names("bnci2014_001")
    assert names[0] == "default" and names[-1] == "reject_train"
    assert "eog_regression" in names and "ica_eog" in names


def test_holm_matches_hand_calculation():
    # sorted 0.01, 0.02, 0.04 → ×3, ×2, ×1 = 0.03, 0.04, 0.04 (kept monotone)
    np.testing.assert_allclose(holm(np.array([0.04, 0.01, 0.02])), [0.04, 0.03, 0.04])
    np.testing.assert_allclose(holm(np.array([0.5, 0.9])), [1.0, 1.0])


@pytest.mark.parametrize("factory", [models.make_mdm, models.make_ts_lr])
def test_riemannian_models_decode_variance_differences(factory, mi_arrays):
    X, y, _ = mi_arrays
    scores = cross_val_score(factory(), X * 1e-5, y, cv=StratifiedKFold(5))
    assert scores.mean() > 0.85


def test_riemannian_models_handle_average_reference_rank(mi_arrays):
    """After the average reference the covariance has rank C − 1; OAS shrinkage must cope."""
    X, y, _ = mi_arrays
    X = (X - X.mean(axis=1, keepdims=True)) * 1e-5
    assert np.linalg.matrix_rank(X[0] @ X[0].T) == X.shape[1] - 1
    for factory in (models.make_mdm, models.make_ts_lr):
        clf = factory().fit(X, y)
        assert np.isfinite(clf.predict_proba(X)).all()


def test_ts_lr_feature_count_is_upper_triangle(mi_arrays):
    X, y, _ = mi_arrays
    clf = models.make_ts_lr().fit(X, y)
    n = X.shape[1]
    assert clf.named_steps["lr"].coef_.shape == (1, n * (n + 1) // 2)


def test_rejection_wrapper_is_clonable_and_offers_predict_proba(mi_arrays):
    from sklearn.base import clone

    X, y, _ = mi_arrays
    wrapper = variants.RejectTrainingOutliers(models.make_mdm(), n_mad=2.5)
    copy = clone(wrapper)
    assert copy.n_mad == 2.5
    assert copy.fit(X, y).predict_proba(X).shape == (len(y), 2)
    assert not hasattr(variants.RejectTrainingOutliers(models.make_mdm()), "decision_function")


def test_comparison_rows_build_two_holm_families():
    rows = []
    rng = np.random.default_rng(0)
    for subject in range(8):
        for variant in ("default", "notch", "bp_8_13"):
            for model in ("csp_lda", "mdm"):
                rows.append(
                    {
                        "subject": subject,
                        "variant": variant,
                        "model": model,
                        "accuracy": 0.7 + 0.05 * rng.standard_normal(),
                    }
                )
    table = variants.comparison_rows(
        pd.DataFrame(rows), ["default", "notch", "bp_8_13"], ["csp_lda", "mdm"]
    )
    assert table.groupby("family").size().to_dict() == {
        "model_vs_csp_lda": 3,
        "variant_vs_default": 4,
    }
    assert (table["pvalue_holm"] >= table["pvalue"]).all()


def test_reproduction_check_compares_with_the_main_run(tmp_path: Path):
    main = tmp_path / "full" / "metrics_per_subject.csv"
    main.parent.mkdir()
    pd.DataFrame(
        {
            "subject": [1, 2, 1, 2],
            "model": ["csp_lda", "csp_lda", "eegnet", "eegnet"],
            "accuracy": [0.8, 0.6, 0.1, 0.1],
        }
    ).to_csv(main, index=False)
    ours = pd.DataFrame(
        {"subject": [1, 2], "variant": "default", "model": "csp_lda", "accuracy": [0.8, 0.6001]}
    )
    check = variants.reproduction_check(ours, main)
    assert check["identical"] and check["n_subjects_compared"] == 2
    assert not variants.reproduction_check(ours, tmp_path / "missing.csv")["available"]


def _write(tmp_path: Path, change) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    change(raw["variants"])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda v: v.update(models=["mdm"]), "must contain csp_lda"),
        (lambda v: v.update(models=["csp_lda", "eegnet"]), "must contain csp_lda"),
        (lambda v: v["line_freq"].pop("physionet"), "one entry per dataset"),
        (lambda v: v["bands"].update(notch=[1, 2]), "reserved"),
        (lambda v: v["bands"].update(bp_x=[30, 8]), "0 < l < h"),
        (lambda v: v.update(reject_mad=0), "positive"),
        (lambda v: v.update(surprise=1), "Unknown"),
    ],
)
def test_invalid_variants_config_is_rejected(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_config(_write(tmp_path, change))


@pytest.mark.data
@pytest.mark.slow
def test_run_variants_on_two_physionet_subjects(cfg, tmp_path):
    physionet = replace(cfg.dataset("physionet"), quick_subjects=(1, 2))
    small = replace(cfg, datasets={**cfg.datasets, "physionet": physionet})
    summary = variants.run_variants(small, "physionet", "quick", n_jobs=1, output_dir=tmp_path)
    assert summary["n_subjects"] == 2
    table = pd.read_csv(tmp_path / "metrics_per_subject.csv")
    names = small.variants.names("physionet")
    assert set(table["variant"]) == set(names)
    assert set(table["model"]) == {"csp_lda", "mdm", "ts_lr"}
    assert len(table) == 2 * len(names) * 3
    # The default variant repeats CSP + LDA of the committed main run for both subjects.
    assert summary["reproduces_main_run"]["identical"]
    assert summary["line_noise"]["filter_gain_db"]["default"] < -60
    families = set(pd.read_csv(tmp_path / "comparisons.csv")["family"])
    assert families == {"variant_vs_default", "model_vs_csp_lda"}
    assert (tmp_path / "subject_info.csv").is_file()
    for name in ("variants.png", "riemann_vs_csp.png", "line_noise.png"):
        assert (tmp_path / "figures" / name).is_file(), name
