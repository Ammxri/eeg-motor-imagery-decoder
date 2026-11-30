import logging
import random

import numpy as np
import torch

from mi_decoder import utils


def test_set_seeds_makes_random_numbers_repeatable():
    utils.set_seeds(7)
    first = (random.random(), np.random.rand(), torch.rand(1).item())  # noqa: NPY002
    utils.set_seeds(7)
    second = (random.random(), np.random.rand(), torch.rand(1).item())  # noqa: NPY002
    assert first == second


def test_json_round_trip_handles_numpy_types(tmp_path):
    data = {"a": np.int64(3), "b": np.float32(0.5), "c": np.arange(3), "d": tmp_path}
    path = utils.write_json(tmp_path / "sub" / "x.json", data)
    back = utils.read_json(path)
    assert back["a"] == 3
    assert back["b"] == 0.5
    assert back["c"] == [0, 1, 2]
    assert back["d"] == tmp_path.as_posix()


def test_data_path_uses_mne_data(monkeypatch, tmp_path):
    target = tmp_path / "eeg"
    monkeypatch.setenv("MNE_DATA", str(target))
    assert utils.data_path() == target
    assert target.is_dir()


def test_load_dotenv_does_not_override_existing(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nMI_TEST_A=from_file\nMI_TEST_B=from_file\nMI_TEST_C=\n", "utf-8")
    monkeypatch.setenv("MI_TEST_B", "from_shell")
    monkeypatch.delenv("MI_TEST_A", raising=False)
    monkeypatch.delenv("MI_TEST_C", raising=False)
    utils.load_dotenv(env)
    assert utils.os.environ["MI_TEST_A"] == "from_file"
    assert utils.os.environ["MI_TEST_B"] == "from_shell"
    assert "MI_TEST_C" not in utils.os.environ
    utils.load_dotenv(tmp_path / "missing.env")  # no error


def test_run_metadata_has_all_fields():
    meta = utils.run_metadata(dataset="physionet", mode="quick", seed=42, n_jobs=1)
    for key in ("dataset", "mode", "seed", "timestamp_utc", "git_revision", "packages"):
        assert key in meta
    assert meta["packages"]["mne"] != "not installed"
    assert meta["packages"]["python"].count(".") == 2


def test_timer_and_logging(caplog):
    utils.setup_logging(logging.INFO)
    with utils.timer() as timing:
        utils.get_logger("test").info("hello")
    assert timing["seconds"] >= 0
