from pathlib import Path

import pytest
import yaml

from mi_decoder.config import DEFAULT_CONFIG, load_config


def _write_variant(tmp_path: Path, change) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    change(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_default_config_loads():
    cfg = load_config()
    physionet = cfg.dataset("physionet")
    assert physionet.runs == (4, 8, 12)
    assert physionet.event_map == {"T1": "left", "T2": "right"}
    assert physionet.subjects("quick") == [1, 2, 3, 4, 5]
    assert physionet.subjects("full") == list(range(1, 110))
    assert cfg.dataset("bnci2014_001").sessions == ("0train", "1test")
    assert cfg.preprocessing.l_freq == 8.0
    assert cfg.preprocessing.h_freq == 30.0
    assert cfg.csp.grid_reg == (None, "ledoit_wolf")
    assert cfg.evaluation.n_permutations("quick") == 20
    assert cfg.evaluation.n_permutations("full") == 200
    assert cfg.results_dir.is_absolute()


def test_unknown_dataset_and_mode_raise():
    cfg = load_config()
    with pytest.raises(ValueError, match="Unknown dataset"):
        cfg.dataset("nope")
    with pytest.raises(ValueError, match="Unknown mode"):
        cfg.dataset("physionet").subjects("medium")


def test_unknown_key_is_rejected(tmp_path):
    path = _write_variant(tmp_path, lambda raw: raw["svm"].update({"gamma": [1, 2]}))
    with pytest.raises(ValueError, match="Unknown keys in section SVMConfig"):
        load_config(path)


def test_unknown_top_level_key_is_rejected(tmp_path):
    path = _write_variant(tmp_path, lambda raw: raw.update({"typo": 1}))
    with pytest.raises(ValueError, match="Unknown top-level keys"):
        load_config(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw["preprocessing"].update({"l_freq": 40.0}), "l_freq < h_freq"),
        (lambda raw: raw["preprocessing"].update({"reference": "Cz"}), "average reference"),
        (
            lambda raw: raw["datasets"]["physionet"].update({"classification_window": [3.0, 5.0]}),
            "classification window",
        ),
        (lambda raw: raw["datasets"]["physionet"].update({"evaluation": "loo"}), "evaluation"),
        (lambda raw: raw["datasets"]["bnci2014_001"].update({"sessions": ["a"]}), "two sessions"),
        (lambda raw: raw["datasets"]["physionet"].update({"event_map": {"T1": "up"}}), "event_map"),
        (lambda raw: raw["eegnet"].update({"valid_fraction": 1.5}), "valid_fraction"),
        (
            lambda raw: raw["cross_subject"]["quick_subjects"].pop("bnci2014_001"),
            "one list per dataset",
        ),
        (lambda raw: raw["cross_subject"].update({"inner_folds": 1}), "at least 2"),
        (
            lambda raw: raw["cross_subject"]["protocols"]["wang2020"].update({"models": ["knn"]}),
            "unknown model",
        ),
        (
            lambda raw: raw["cross_subject"]["protocols"]["hewu2020"].update({"sessions": ["x"]}),
            "unknown session",
        ),
        (lambda raw: raw["online"].update({"dataset": "physionet"}), "two sessions"),
        (lambda raw: raw["online"].update({"chunk": 0.5}), "chunk <= step < window"),
        (lambda raw: raw["online"].update({"decision_window": [3.0, 1.0]}), "invalid time span"),
    ],
)
def test_inconsistent_values_raise(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_config(_write_variant(tmp_path, change))
