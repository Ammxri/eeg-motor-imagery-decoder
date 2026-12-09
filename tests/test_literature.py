import numpy as np
import pytest
import yaml

from mi_decoder import literature as lit
from mi_decoder.utils import write_json


def _published(tmp_path, entries):
    path = tmp_path / "published.yaml"
    path.write_text(yaml.safe_dump({"entries": entries}), encoding="utf-8")
    return path


def _entry(**changes):
    entry = {
        "id": "x",
        "dataset": "physionet",
        "evaluation": "leave one subject out",
        "model": "CSP + LDA",
        "metric": "accuracy",
        "value": 0.7,
        "source": "Someone (2020)",
        "where": "Table 1",
        "ours": {"run": "physionet/loso-full", "model": "csp_lda"},
        "differences": "none",
    }
    entry.update(changes)
    return entry


def test_shipped_file_is_valid():
    entries = lit.load_published()
    assert len(entries) >= 8
    lotte = next(e for e in entries if e["id"] == "lotte2011_cross_session")
    assert lotte["value"] == pytest.approx(np.mean(lotte["per_subject"]))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"value": 67.75}, "fraction"),
        ({"per_subject": [0.5, 0.6]}, "either value or per_subject"),
    ],
)
def test_bad_entries_are_rejected(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        lit.load_published(_published(tmp_path, [_entry(**changes)]))


def test_missing_key_is_rejected(tmp_path):
    entry = _entry()
    del entry["where"]
    with pytest.raises(ValueError, match="missing keys"):
        lit.load_published(_published(tmp_path, [entry]))


def test_comparison_uses_our_summary_and_reports_missing_runs(tmp_path):
    results = tmp_path / "results"
    write_json(
        results / "physionet" / "loso-full" / "summary.json",
        {"n_subjects": 106, "metrics": {"csp_lda": {"accuracy": {"mean": 0.55}}}},
    )
    path = _published(
        tmp_path,
        [_entry(), _entry(id="y", ours={"run": "physionet/loso-wang2020-full", "model": "eegnet"})],
    )
    table = lit.write_comparison(results, path)
    assert table.loc[0, "ours"] == pytest.approx(0.55)
    assert table.loc[0, "difference"] == pytest.approx(-0.15)
    assert table.loc[0, "n_subjects"] == 106
    assert np.isnan(table.loc[1, "ours"])
    markdown = (results / "literature_comparison.md").read_text(encoding="utf-8")
    assert "not run yet" in markdown
    assert "-0.150" in markdown
    assert (results / "figures" / "literature_comparison.png").is_file()
