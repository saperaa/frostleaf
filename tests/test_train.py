"""Tests for src/train.py on tiny in-memory data (no PlantVillage download needed)."""

import csv
import json
import os

import keras
import numpy as np
import pytest

from src.config import load_config
from src.data import make_dataset
from src.precision import PrecisionModel
from src.train import (
    apply_precision_policy,
    build_optimizer,
    change_name,
    config_for_model,
    run,
    take_fraction,
)

CLASSES = ["a", "b", "c"]
SIZE = 16


def _tiny_builder(cfg, num_classes):
    """A small CNN that follows the src.models contract (precision from cfg)."""
    inputs = keras.Input((SIZE, SIZE, 3))
    x = keras.layers.Conv2D(4, 3, padding="same", activation="relu")(inputs)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    p = cfg["precision"]
    return PrecisionModel(inputs, outputs, precision=p["mode"],
                          weight_decay=p.get("weight_decay", 0.0),
                          decay_mode=p.get("decay_mode", "fused"))


def _data(n_train=48, n_val=24, batch_size=8):
    # tf.data shuffle seeds combine with the global seed, so seed first, as
    # src.train.run does before it loads PlantVillage.
    keras.utils.set_random_seed(42)
    rng = np.random.default_rng(0)
    train_y = np.arange(n_train) % 3
    val_y = np.arange(n_val) % 3
    train_x = rng.integers(0, 256, size=(n_train, SIZE, SIZE, 3), dtype=np.uint8)
    val_x = rng.integers(0, 256, size=(n_val, SIZE, SIZE, 3), dtype=np.uint8)
    train_ds = make_dataset(train_x, train_y, training=True, image_size=SIZE,
                            batch_size=batch_size, augmentation=["flip"], seed=0)
    val_ds = make_dataset(val_x, val_y, training=False, image_size=SIZE, batch_size=batch_size)
    return train_ds, val_ds, CLASSES, train_y


def _cfg(**precision):
    cfg = load_config("base.yaml")
    cfg["train"].update({"epochs": 2, "batch_size": 8, "lr": 1e-3, "optimizer": "adam"})
    cfg["precision"].update(precision)
    return cfg


def _empty_log(tmp_path):
    src = os.path.join(os.path.dirname(__file__), "..", "experiments", "log.csv")
    with open(src, newline="", encoding="utf-8") as f:
        header = f.readline()
    path = tmp_path / "log.csv"
    path.write_text(header, encoding="utf-8")
    return str(path)


def _run(tmp_path, cfg, **kwargs):
    return run(cfg, author="test", config_file="base.yaml", data=_data(),
               builder=_tiny_builder, log_csv=_empty_log(tmp_path),
               curves_dir=str(tmp_path / "curves"), runs_dir=str(tmp_path / "runs"),
               verbose=0, **kwargs)


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ helpers

def test_change_name():
    assert change_name("base.yaml") == "ref"
    assert change_name("model_a.yaml") == "ref"
    assert change_name("configs/abl_precision_bf16_rtn.yaml") == "precision_bf16_rtn"


@pytest.mark.parametrize("name", ["sgd", "sgd_momentum", "adam"])
def test_optimizers_have_no_builtin_weight_decay(name):
    opt = build_optimizer(name, 1e-3)
    assert not getattr(opt, "weight_decay", None)


def test_sgd_momentum_uses_momentum():
    assert build_optimizer("sgd_momentum", 1e-3).momentum == pytest.approx(0.9)
    assert build_optimizer("sgd", 1e-3).momentum == 0.0


def test_unknown_optimizer_and_precision_are_errors():
    with pytest.raises(ValueError):
        build_optimizer("rmsprop", 1e-3)
    with pytest.raises(ValueError):
        config_for_model(_cfg(mode="fp16"))


def test_mixed_maps_to_fp32_weights_without_changing_cfg():
    cfg = _cfg(mode="mixed")
    out = config_for_model(cfg)
    assert out["precision"]["mode"] == "fp32"
    assert cfg["precision"]["mode"] == "mixed"


def test_take_fraction_keeps_at_least_one_batch():
    ds = _data()[0]
    assert len(list(take_fraction(ds, 0.25, 48, 8))) == 2
    assert len(list(take_fraction(ds, 0.01, 48, 8))) == 1
    assert take_fraction(ds, 1.0, 48, 8) is ds
    with pytest.raises(ValueError):
        take_fraction(ds, 0.0, 48, 8)


# ----------------------------------------------------------------- full runs

def test_fp32_run_writes_log_row_curves_and_run_folder(tmp_path):
    out = _run(tmp_path, _cfg(mode="fp32"))
    rows = _rows(tmp_path / "log.csv")
    assert len(rows) == 1
    row = rows[0]
    assert row["run_id"] == out["run_id"]
    assert row["run_id"].endswith("-modelC-ref-s42")  # base.yaml is Model C
    assert row["precision"] == "fp32" and row["optimizer"] == "adam"
    assert row["class_weights"] == "balanced" and row["augmentation"] == "flip+rotate"
    assert 1 <= int(row["epochs_run"]) <= 2
    assert 0.0 <= float(row["val_macro_f1"]) <= 1.0
    assert int(row["params"]) == out["model"].count_params()
    assert os.path.exists(out["paths"]["curves"])
    for name in ("val_metrics.json", "history.json", "config.json",
                 "val_confusion_matrix.png", "model.weights.h5"):
        assert os.path.exists(os.path.join(out["paths"]["run_dir"], name)), name
    with open(os.path.join(out["paths"]["run_dir"], "val_metrics.json")) as f:
        assert json.load(f)["n_samples"] == 24


def test_bf16_run_logs_freeze_metrics_and_keeps_bf16_weights(tmp_path):
    out = _run(tmp_path, _cfg(mode="bf16_rtn"))
    row = _rows(tmp_path / "log.csv")[0]
    assert row["precision"] == "bf16_rtn"
    assert row["mean_freeze_rate"] != "" and row["mean_update_ratio"] != ""
    for var in out["model"].trainable_variables:
        bits = np.asarray(var).astype(np.float32).view(np.uint32)
        assert np.all((bits & 0xFFFF) == 0), var.path


def test_mixed_run_restores_float32_policy(tmp_path):
    _run(tmp_path, _cfg(mode="mixed"))
    assert keras.mixed_precision.global_policy().name == "float32"
    assert _rows(tmp_path / "log.csv")[0]["precision"] == "mixed"


def test_smoke_options_are_noted_in_the_row(tmp_path):
    out = _run(tmp_path, _cfg(mode="fp32"), train_fraction=0.5, val_limit=10)
    row = _rows(tmp_path / "log.csv")[0]
    assert "train fraction 0.5" in row["notes"] and "val limited to 10" in row["notes"]
    with open(os.path.join(out["paths"]["run_dir"], "val_metrics.json")) as f:
        assert json.load(f)["n_samples"] == 10


def test_epochs_cap_is_noted_in_the_row(tmp_path):
    _run(tmp_path, _cfg(mode="fp32"), epochs_cap=2)
    assert "epochs capped at 2" in _rows(tmp_path / "log.csv")[0]["notes"]


def test_no_log_writes_no_row(tmp_path):
    out = run(_cfg(mode="fp32"), author="test", config_file="base.yaml", data=_data(),
              builder=_tiny_builder, log_csv=None, curves_dir=str(tmp_path / "c"),
              runs_dir=str(tmp_path / "r"), save_weights=False, verbose=0)
    assert out["paths"]["weights"] is None
    assert os.path.exists(out["paths"]["curves"])


def test_class_weights_off(tmp_path):
    cfg = _cfg(mode="fp32")
    cfg["data"]["class_weights"] = False
    _run(tmp_path, cfg)
    assert _rows(tmp_path / "log.csv")[0]["class_weights"] == "none"


def test_model_a_config():
    cfg = load_config("model_a.yaml")
    assert cfg["model"]["name"] == "model_a_scratch"
    assert cfg["train"]["lr"] == pytest.approx(1e-3)
    assert cfg["precision"]["mode"] == "fp32"


@pytest.mark.parametrize("name,lr", [("final_candidate_lr1e-4.yaml", 1e-4), ("final_candidate_lr1e-5.yaml", 1e-5)])
def test_final_candidates(name, lr):
    cfg = load_config(name)
    assert cfg["model"]["name"] == "model_c_finetune"
    assert cfg["model"]["unfreeze_blocks"] == 2
    assert cfg["train"]["lr"] == pytest.approx(lr)
    assert cfg["train"]["epochs"] == 30 and cfg["precision"]["mode"] == "fp32"


def test_same_seed_gives_same_result(tmp_path):
    # Last test in the file: op determinism stays on for the rest of the process.
    import tensorflow as tf

    tf.config.experimental.enable_op_determinism()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _run(tmp_path / "a", _cfg(mode="fp32"))
    b = _run(tmp_path / "b", _cfg(mode="fp32"))
    wa = [np.asarray(v) for v in a["model"].trainable_variables]
    wb = [np.asarray(v) for v in b["model"].trainable_variables]
    assert all(np.allclose(x, y) for x, y in zip(wa, wb))
