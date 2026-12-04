"""Tests for Models A, B and C in src/models.py (#17).

ResNet-50 is built with ``model.weights: None`` so no ImageNet download is
needed; parameter counts do not depend on the weights' values.
"""

import copy

import keras
import numpy as np
import pytest

from src.config import load_config
from src.models import build_model_a_scratch, build_model_b_frozen, build_model_c_finetune
from src.precision import PrecisionModel

NUM_CLASSES = 38


def _cfg(image_size=160, **model):
    """base.yaml with no ImageNet download, optionally overriding model keys."""
    cfg = copy.deepcopy(load_config("base.yaml"))
    cfg["data"]["image_size"] = image_size
    cfg["model"]["weights"] = None
    cfg["model"].update(model)
    return cfg


def _counts(model):
    """(total, trainable, non-trainable) parameter counts."""
    trainable = sum(int(np.prod(v.shape)) for v in model.trainable_weights)
    non_trainable = sum(int(np.prod(v.shape)) for v in model.non_trainable_weights)
    return model.count_params(), trainable, non_trainable


# ----------------------------------------------------------------- hand counts
# These numbers are the hand counts in report/model_a_design.md and
# report/model_b_c_design.md; the tests check them against Keras at 160 px.

def test_model_a_matches_design_note_at_160px():
    """Model A: 400,102 params (399,142 trainable), 38-way softmax output."""
    model = build_model_a_scratch(_cfg(), NUM_CLASSES)
    assert isinstance(model, PrecisionModel)
    assert model.output_shape == (None, NUM_CLASSES)
    assert _counts(model) == (400_102, 399_142, 960)
    assert model.get_layer("block4_pool").output.shape[1:] == (10, 10, 256)


def test_model_b_counts_at_160px():
    """Model B: whole ResNet-50 frozen, only the 77,862-weight head trains."""
    model = build_model_b_frozen(_cfg(), NUM_CLASSES)
    assert isinstance(model, PrecisionModel)
    assert model.output_shape == (None, NUM_CLASSES)
    assert _counts(model) == (23_665_574, 77_862, 23_587_712)


def test_model_c_counts_at_160px():
    """Model C: conv5 convolutions + head train; BatchNorm stays frozen."""
    model = build_model_c_finetune(_cfg(), NUM_CLASSES)
    assert model.output_shape == (None, NUM_CLASSES)
    assert _counts(model) == (23_665_574, 15_031_334, 8_634_240)
    trainable_layers = {w.path.split("/")[-2] for w in model.trainable_weights}
    assert all(n.startswith("conv5_") or n == "classifier" for n in trainable_layers)
    assert not any(n.endswith("_bn") for n in trainable_layers)


def test_model_c_two_blocks_counts():
    """#18 ablation: conv4 + conv5 unfrozen adds conv4's 7,088,128 conv weights."""
    model = build_model_c_finetune(_cfg(unfreeze_blocks=2), NUM_CLASSES)
    assert _counts(model) == (23_665_574, 22_119_462, 1_546_112)


def test_model_c_without_unfrozen_block_is_model_b():
    """unfreeze_last_block: false gives the same trainable set as Model B."""
    model = build_model_c_finetune(_cfg(unfreeze_last_block=False), NUM_CLASSES)
    assert _counts(model)[1] == 77_862
    with pytest.raises(ValueError):
        build_model_c_finetune(_cfg(unfreeze_blocks=5), NUM_CLASSES)


# ----------------------------------------------------------------- behaviour

def test_resnet_preprocess_matches_keras():
    """The in-model preprocessing equals preprocess_input on 0-255 pixels."""
    model = build_model_b_frozen(_cfg(image_size=32), NUM_CLASSES)
    layer = model.get_layer("resnet_preprocess")
    x = np.random.default_rng(0).uniform(0, 1, size=(2, 32, 32, 3)).astype("float32")
    expected = keras.applications.resnet50.preprocess_input(x * 255.0)
    np.testing.assert_allclose(np.asarray(layer(x)), np.asarray(expected), atol=1e-4)


def test_model_c_train_step_updates_only_conv5_and_head():
    """One fp32 Adam step: conv5 and the head move; conv4, BatchNorm stats do not."""
    keras.utils.set_random_seed(0)
    model = build_model_c_finetune(_cfg(image_size=64), NUM_CLASSES)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    base = model.get_layer("resnet50")
    watched = {
        "conv5": base.get_layer("conv5_block3_3_conv").kernel,
        "conv4": base.get_layer("conv4_block6_3_conv").kernel,
        "bn_mean": base.get_layer("conv5_block3_3_bn").moving_mean,
        "head": model.get_layer("classifier").kernel,
    }
    before = {k: v.numpy().copy() for k, v in watched.items()}

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, size=(4, 64, 64, 3)).astype("float32")
    y = rng.integers(0, NUM_CLASSES, size=4)
    model.fit(x, y, batch_size=4, epochs=1, verbose=0)

    assert not np.array_equal(watched["conv5"].numpy(), before["conv5"])
    assert not np.array_equal(watched["head"].numpy(), before["head"])
    np.testing.assert_array_equal(watched["conv4"].numpy(), before["conv4"])
    np.testing.assert_array_equal(watched["bn_mean"].numpy(), before["bn_mean"])


def test_models_report_backbone_and_head_freeze_rates():
    """Every model reports freeze_rate_backbone / _head when trained in bf16."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, size=(4, 32, 32, 3)).astype("float32")
    y = rng.integers(0, NUM_CLASSES, size=4)
    for builder in (build_model_a_scratch, build_model_c_finetune):
        cfg = _cfg(image_size=32)
        cfg["precision"]["mode"] = "bf16_rtn"
        model = builder(cfg, NUM_CLASSES)
        model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy")
        model.quantize_weights()
        history = model.fit(x, y, batch_size=4, epochs=1, verbose=0).history
        for key in ("freeze_rate_backbone", "freeze_rate_head",
                    "update_ratio_backbone", "update_ratio_head"):
            assert key in history, (builder.__name__, key)


def test_model_c_init_from_loads_model_b_weights(tmp_path):
    """model.init_from starts Model C from a trained Model B (head included)."""
    keras.utils.set_random_seed(0)
    model_b = build_model_b_frozen(_cfg(image_size=32), NUM_CLASSES)
    head = model_b.get_layer("classifier")
    head.kernel.assign(np.full(head.kernel.shape, 0.123, "float32"))  # "trained" head
    path = str(tmp_path / "model_b.weights.h5")
    model_b.save_weights(path)

    keras.utils.set_random_seed(1)  # different random init, so a match proves the load
    model_c = build_model_c_finetune(_cfg(image_size=32, init_from=path), NUM_CLASSES)
    np.testing.assert_array_equal(model_c.get_layer("classifier").kernel.numpy(),
                                  head.kernel.numpy())
    for w_b, w_c in zip(model_b.weights, model_c.weights):
        np.testing.assert_array_equal(w_b.numpy(), w_c.numpy())

    with pytest.raises(FileNotFoundError):
        build_model_c_finetune(_cfg(image_size=32, init_from=str(tmp_path / "missing.h5")),
                               NUM_CLASSES)


def test_mixed_policy_keeps_preprocess_and_softmax_in_float32():
    """Under mixed_bfloat16 the backbone computes in bf16, the ends stay fp32."""
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    try:
        model = build_model_c_finetune(_cfg(image_size=32), NUM_CLASSES)
        assert model.get_layer("resnet_preprocess").compute_dtype == "float32"
        assert model.get_layer("classifier").compute_dtype == "float32"
        assert model.get_layer("resnet50").get_layer("conv1_conv").compute_dtype == "bfloat16"
        out = model(np.zeros((1, 32, 32, 3), "float32"), training=False)
        assert keras.backend.standardize_dtype(out.dtype) == "float32"
    finally:
        keras.mixed_precision.set_global_policy("float32")


def test_model_a_runs_through_train_py(tmp_path):
    """Model A trains end to end through src.train.run and logs its parameter count."""
    from src.train import run
    from tests.test_train import _data, _empty_log

    cfg = load_config("model_a.yaml")
    cfg["data"]["image_size"] = 16
    cfg["train"].update({"epochs": 1, "batch_size": 8})
    cfg["precision"]["mode"] = "bf16_sr"
    result = run(cfg, author="test", config_file="model_a.yaml", data=_data(),
                 builder=build_model_a_scratch, log_csv=_empty_log(tmp_path),
                 curves_dir=str(tmp_path / "curves"), runs_dir=str(tmp_path / "runs"),
                 save_weights=False, verbose=0)
    assert result["row"]["params"] == 400_102 - 256 * 38 - 38 + 256 * 3 + 3  # 3 classes
    assert "mean_freeze_rate" in result["row"]
