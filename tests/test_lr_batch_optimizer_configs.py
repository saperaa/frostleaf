"""Checks on the #23 and #24 configs: each run changes exactly the factors it says it changes.

The rule for every Phase 3 run is ONE factor changed from configs/base.yaml. The #24
bf16 runs change two (optimizer and precision) on purpose: they are the cells of the
optimizer x precision table, and their fp32 partners change the optimizer only.
"""

import pytest

from src.config import load_config
from src.train import OPTIMIZERS, PRECISION_CHOICES, change_name

# config file -> the settings it must change from base.yaml, as (section, key): value
EXPECTED = {
    "abl_lr_1e-4.yaml": {("train", "lr"): 1e-4},
    "abl_lr_1e-6.yaml": {("train", "lr"): 1e-6},
    "abl_batch_16.yaml": {("train", "batch_size"): 16},
    "abl_batch_64.yaml": {("train", "batch_size"): 64},
    "abl_optimizer_sgd.yaml": {("train", "optimizer"): "sgd"},
    "abl_optimizer_sgd_momentum.yaml": {("train", "optimizer"): "sgd_momentum"},
    "abl_optimizer_sgd_bf16_rtn.yaml": {("train", "optimizer"): "sgd",
                                        ("precision", "mode"): "bf16_rtn"},
    "abl_optimizer_sgd_momentum_bf16_rtn.yaml": {("train", "optimizer"): "sgd_momentum",
                                                 ("precision", "mode"): "bf16_rtn"},
}


def _flatten(cfg: dict) -> dict:
    """{"train": {"lr": 1e-5}} -> {("train", "lr"): 1e-5}; top-level keys keep a 1-tuple."""
    flat = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            for sub, v in value.items():
                flat[(key, sub)] = v
        else:
            flat[(key,)] = value
    return flat


def _changes(config_file: str) -> dict:
    """The settings where this config differs from base.yaml."""
    base = _flatten(load_config("base.yaml"))
    cfg = _flatten(load_config(config_file))
    assert set(cfg) == set(base), "a config must not add or drop settings"
    return {k: v for k, v in cfg.items() if v != base[k]}


@pytest.mark.parametrize("config_file", sorted(EXPECTED))
def test_config_changes_only_its_factor(config_file):
    assert _changes(config_file) == EXPECTED[config_file]


@pytest.mark.parametrize("config_file", sorted(EXPECTED))
def test_values_are_ones_train_py_accepts(config_file):
    cfg = load_config(config_file)
    assert cfg["train"]["optimizer"] in OPTIMIZERS
    assert cfg["precision"]["mode"] in PRECISION_CHOICES
    assert cfg["model"]["name"] == "model_c_finetune"
    assert cfg["seed"] == 42


def test_lr_values_are_read_as_numbers():
    # YAML reads "1e-4" (no dot) as a string; the configs write 1.0e-4 so it is a float.
    for config_file in ("abl_lr_1e-4.yaml", "abl_lr_1e-6.yaml"):
        assert isinstance(load_config(config_file)["train"]["lr"], float)


def test_run_ids_name_the_factor():
    assert change_name("abl_lr_1e-4.yaml") == "lr_1e-4"
    assert change_name("abl_batch_64.yaml") == "batch_64"
    assert change_name("abl_optimizer_sgd_bf16_rtn.yaml") == "optimizer_sgd_bf16_rtn"
