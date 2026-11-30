"""Integration tests on one real subject (needs the PhysioNet download, cached in CI)."""

from dataclasses import replace

import pandas as pd
import pytest
import yaml

from mi_decoder import pipeline
from mi_decoder.__main__ import main
from mi_decoder.config import DEFAULT_CONFIG
from mi_decoder.utils import read_json

pytestmark = [pytest.mark.data, pytest.mark.slow]


@pytest.fixture(scope="module")
def small_cfg(cfg):
    """Subject 1 only and a one-point SVM grid, so the integration test stays fast."""
    physionet = replace(cfg.dataset("physionet"), quick_subjects=(1,))
    return replace(
        cfg,
        datasets={**cfg.datasets, "physionet": physionet},
        csp=replace(cfg.csp, grid_n_components=(4,), grid_reg=(None,)),
        svm=replace(cfg.svm, kernels=("linear",), C=(1.0,), inner_folds=3),
        eegnet=replace(cfg.eegnet, max_epochs=4, patience=2),
    )


def test_process_subject_1(small_cfg):
    outcome = pipeline.process_subject(small_cfg, "physionet", 1, "quick", eegnet=False)
    assert outcome.excluded is None
    assert (outcome.counts.left, outcome.counts.right) == (23, 22)
    assert set(outcome.results) == {"csp_lda", "csp_svm"}
    assert outcome.results["csp_lda"].metrics["accuracy"] > 0.6
    assert outcome.permutation.pvalue < 0.1
    centers, accuracy = outcome.sliding
    assert len(centers) == len(accuracy) > 30
    assert outcome.spectra["psd"]["left"].shape[0] == 2


def test_missing_subject_is_excluded_with_reason(small_cfg):
    outcome = pipeline.process_subject(small_cfg, "physionet", 999, "quick", eegnet=False)
    assert outcome.excluded.startswith("loading failed")


def test_run_dataset_writes_every_file(small_cfg, tmp_path):
    summary = pipeline.run_dataset(small_cfg, "physionet", "quick", n_jobs=1, output_dir=tmp_path)
    for name in (
        "metrics_per_subject.csv",
        "model_comparison.csv",
        "hyperparameters.csv",
        "excluded_subjects.csv",
        "time_resolved_accuracy.csv",
        "summary.json",
        "reference_check.json",
    ):
        assert (tmp_path / name).is_file(), name
    figures = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert {
        "psd_c3_c4.png",
        "csp_patterns.png",
        "subject_accuracy.png",
        "confusion_matrix.png",
        "model_comparison.png",
        "erd_ers_c3_c4.png",
        "time_resolved_accuracy.png",
        "filter_response.png",
        "psd_before_after_filter.png",
        "eegnet_learning_curves.png",
    } <= figures
    assert summary["eegnet_training"]["n_fits"] == 5
    assert set(pd.read_csv(tmp_path / "model_comparison.csv")["model_b"]) == {"csp_svm", "eegnet"}
    saved = read_json(tmp_path / "summary.json")
    for key in ("packages", "seed", "git_revision", "timestamp_utc", "mode"):
        assert key in saved["metadata"]
    assert saved["excluded_subjects"] == []
    assert saved["runtime_seconds"]["total"] > 0
    assert summary["reference_check"]["passed"]
    per_subject = pd.read_csv(tmp_path / "metrics_per_subject.csv")
    assert per_subject["perm_pvalue"].notna().sum() == 1


def test_cli_reference_and_run(small_cfg, tmp_path):
    assert main(["reference"]) == 0
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["results_dir"] = str(tmp_path)
    raw["datasets"]["physionet"]["quick_subjects"] = [1]
    raw["csp"].update(grid_n_components=[4], grid_reg=[None])
    raw["svm"].update(kernels=["linear"], C=[1.0], inner_folds=3)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["--config", str(config), "download", "--dataset", "physionet"]) == 0
    code = main(
        ["--config", str(config), "run", "--dataset", "physionet", "--n-jobs", "1", "--no-eegnet"]
    )
    assert code == 0
    assert (tmp_path / "physionet" / "quick" / "summary.json").is_file()
