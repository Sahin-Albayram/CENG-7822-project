"""Tests for drl2/config.py, logger.py, utils.py. Written by AI agent (see docs/PROVENANCE.md)."""

import csv

import pytest
import torch
import yaml

from drl2.config import dump_config, load_config
from drl2.logger import CSVLogger
from drl2.utils import soft_update


def test_config_layers():
    cfg = load_config("drq", ["task=walker-walk", "lr=3e-4"])
    assert cfg["method"] == "drq" and cfg["drq_K"] == 2  # drq.yaml adds its keys
    assert cfg["action_repeat"] == 2  # from tasks.yaml
    assert cfg["lr"] == 3e-4  # CLI override, parsed as a number
    assert load_config("curl")["render_size"] == 100
    assert load_config("state_sac")["obs_type"] == "state"
    # State SAC uses the pixel methods' action repeat (DIARY 2026-12-18); repeat 1 only by override.
    for task, repeat in (("cartpole-swingup", 8), ("walker-walk", 2), ("cheetah-run", 4)):
        assert load_config("state_sac", [f"task={task}"])["action_repeat"] == repeat
    assert load_config("state_sac", ["task=cheetah-run", "action_repeat=1"])["action_repeat"] == 1
    assert load_config("drq", ["task=cheetah-run"])["action_repeat"] == 4


def test_task_overrides():
    assert load_config("curl", ["task=cheetah-run"])["lr"] == 2e-4      # CURL T3
    assert load_config("curl", ["task=walker-walk"])["lr"] == 1e-3
    assert load_config("curl", ["task=cheetah-run", "lr=5e-4"])["lr"] == 5e-4  # CLI wins
    assert load_config("drq", ["task=cheetah-run"])["lr"] == 1e-3


def test_config_rejects_unknown_key_and_method():
    with pytest.raises(KeyError):
        load_config("drq", ["learning_rate=1"])
    with pytest.raises(ValueError):
        load_config("not_a_method")


def test_dump_config_has_metadata(tmp_path):
    cfg = load_config("pixel_sac")
    dump_config(cfg, tmp_path / "config.yaml")
    saved = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert saved["method"] == "pixel_sac"
    for key in ("hostname", "git_commit", "torch", "backend", "gpu"):
        assert key in saved["_meta"]


def test_csv_logger_appends_and_flushes(tmp_path):
    log = CSVLogger(tmp_path / "train.csv")
    log.log({"step": 0, "loss": torch.tensor(1.5)})
    log.log({"step": 1, "loss": 2.0})
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))  # readable before close
    assert rows == [{"step": "0", "loss": "1.5"}, {"step": "1", "loss": "2.0"}]
    with pytest.raises(KeyError):
        log.log({"step": 2, "new_col": 1})
    log.close()


def test_soft_update():
    net, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    before = target.weight.detach().clone()
    soft_update(net, target, tau=0.1)
    torch.testing.assert_close(target.weight, 0.9 * before + 0.1 * net.weight.detach())
