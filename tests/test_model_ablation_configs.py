"""Checks on the #17 reference and #18-#20 ablation configs (Model Architect).

Each config must change exactly the settings it says it changes from its
reference: base.yaml (Model C), model_a.yaml (Model A) or, for the #20 pair,
each other.
"""

import copy

import pytest

from src.config import load_config
from src.models import build_model_a_scratch, build_model_c_finetune
from src.train import PRECISION_CHOICES, change_name

# config file -> (reference config, {(section, key): new value})
EXPECTED = {
    "model_b.yaml": ("base.yaml", {("model", "name"): "model_b_frozen", ("train", "lr"): 1e-3}),
    # 18: regularisation and unfrozen depth on Model C
    "abl_dropout_0.0.yaml": ("base.yaml", {("model", "dropout"): 0.0}),
    "abl_dropout_0.5.yaml": ("base.yaml", {("model", "dropout"): 0.5}),
    "abl_unfreeze_2blocks.yaml": ("base.yaml", {("model", "unfreeze_blocks"): 2}),
    # 19: precision on Model C (fp32 = base.yaml) and on Model A (fp32 = model_a.yaml)
    "abl_precision_mixed.yaml": ("base.yaml", {("precision", "mode"): "mixed"}),
    "abl_precision_bf16_rtn.yaml": ("base.yaml", {("precision", "mode"): "bf16_rtn"}),
    "abl_precision_bf16_sr.yaml": ("base.yaml", {("precision", "mode"): "bf16_sr"}),
    "abl_precision_a_mixed.yaml": ("model_a.yaml", {("precision", "mode"): "mixed"}),
    "abl_precision_a_bf16_rtn.yaml": ("model_a.yaml", {("precision", "mode"): "bf16_rtn"}),
    "abl_precision_a_bf16_sr.yaml": ("model_a.yaml", {("precision", "mode"): "bf16_sr"}),
    # 20: the fused/separate pair differs ONLY in decay_mode
    "abl_decay_fused.yaml": ("abl_precision_bf16_rtn.yaml", {("precision", "weight_decay"): 1e-4}),
    "abl_decay_separate.yaml": ("abl_decay_fused.yaml", {("precision", "decay_mode"): "separate"}),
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


def _changes(config_file: str, reference: str) -> dict:
    """Settings where ``config_file`` differs from ``reference`` (added keys count)."""
    ref = _flatten(load_config(reference))
    cfg = _flatten(load_config(config_file))
    assert set(ref) <= set(cfg), "a config must not drop settings"
    return {k: v for k, v in cfg.items() if ref.get(k, object()) != v}


@pytest.mark.parametrize("config_file", sorted(EXPECTED))
def test_config_changes_only_its_factor(config_file):
    """Each config differs from its reference in exactly the listed settings."""
    reference, expected = EXPECTED[config_file]
    assert _changes(config_file, reference) == expected


@pytest.mark.parametrize("config_file", sorted(EXPECTED))
def test_config_values_are_accepted(config_file):
    """Seed 42, a precision mode train.py knows, and numbers read as floats."""
    cfg = load_config(config_file)
    assert cfg["seed"] == 42
    assert cfg["precision"]["mode"] in PRECISION_CHOICES
    assert isinstance(cfg["train"]["lr"], float)
    assert isinstance(cfg["precision"]["weight_decay"], float)


def test_decay_pair_is_bf16_rtn_with_decay():
    """Both #20 runs store weights in bf16 (RTN) and use weight decay 1e-4."""
    for config_file in ("abl_decay_fused.yaml", "abl_decay_separate.yaml"):
        p = load_config(config_file)["precision"]
        assert (p["mode"], p["weight_decay"]) == ("bf16_rtn", 1e-4)


@pytest.mark.parametrize("config_file", ["abl_unfreeze_2blocks.yaml", "abl_dropout_0.5.yaml",
                                         "abl_decay_separate.yaml", "abl_precision_a_bf16_sr.yaml"])
def test_config_builds_its_model(config_file):
    """The config's settings reach the model (built small, no ImageNet download)."""
    cfg = copy.deepcopy(load_config(config_file))
    cfg["data"]["image_size"] = 32
    cfg["model"]["weights"] = None
    builder = (build_model_a_scratch if cfg["model"]["name"] == "model_a_scratch"
               else build_model_c_finetune)
    model = builder(cfg, 38)
    assert model.precision == cfg["precision"]["mode"]
    assert model.decay_mode == cfg["precision"]["decay_mode"]
    assert model.weight_decay == cfg["precision"]["weight_decay"]
    assert model.get_layer("dropout").rate == cfg["model"]["dropout"]


def test_run_ids_name_the_factor():
    """Run IDs (src.train.change_name) say which factor the run changed."""
    assert change_name("abl_dropout_0.0.yaml") == "dropout_0.0"
    assert change_name("abl_unfreeze_2blocks.yaml") == "unfreeze_2blocks"
    assert change_name("abl_precision_a_bf16_rtn.yaml") == "precision_a_bf16_rtn"
    assert change_name("abl_decay_separate.yaml") == "decay_separate"
    assert change_name("model_b.yaml") == "ref"
