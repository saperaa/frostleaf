"""Tests for the #25 error-analysis tools (src/evaluate.py additions and
src/error_analysis.py) on tiny models and data; no PlantVillage needed."""

import json
import os

import keras
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data import make_dataset
from src.error_analysis import (
    analyze_run,
    compare_background,
    pick_gradcam_examples,
    runs_with_weights,
)
from src.evaluate import (
    background_attention,
    grad_cam,
    gradcam_model,
    leaf_mask,
    most_confused_pairs,
    plot_roc_curves,
    short_name,
    worst_from_arrays,
    worst_predictions,
)
from src.precision import PrecisionModel
from src.train import run

SIZE = 16
CLASSES = ["Corn_(maize)___Common_rust_", "Corn_(maize)___healthy", "Tomato___Early_blight"]


def _flat_builder(cfg, num_classes):
    """Model A-like: conv blocks at the top level."""
    inputs = keras.Input((SIZE, SIZE, 3))
    x = keras.layers.Conv2D(4, 3, padding="same", activation="relu", name="conv1")(inputs)
    x = keras.layers.Conv2D(6, 3, padding="same", activation="relu", name="conv2")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    p = cfg["precision"]
    return PrecisionModel(inputs, outputs, precision=p["mode"])


def _nested_builder(cfg, num_classes):
    """Model C-like: a backbone sub-model called with training=False, then a head."""
    bi = keras.Input((SIZE, SIZE, 3))
    bx = keras.layers.Conv2D(5, 3, padding="same", activation="relu")(bi)
    bx = keras.layers.BatchNormalization()(bx)
    backbone = keras.Model(bi, bx, name="backbone")
    inputs = keras.Input((SIZE, SIZE, 3))
    x = backbone(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return PrecisionModel(inputs, outputs, precision=cfg["precision"]["mode"])


def _cfg():
    cfg = load_config("base.yaml")
    cfg["train"].update({"epochs": 2, "batch_size": 8, "lr": 1e-3})
    return cfg


def _data(n_train=48, n_val=40):
    keras.utils.set_random_seed(42)
    rng = np.random.default_rng(0)
    ty, vy = np.arange(n_train) % 3, np.arange(n_val) % 3
    tx = rng.integers(0, 256, size=(n_train, SIZE, SIZE, 3), dtype=np.uint8)
    vx = rng.integers(0, 256, size=(n_val, SIZE, SIZE, 3), dtype=np.uint8)
    train_ds = make_dataset(tx, ty, training=True, image_size=SIZE, batch_size=8, seed=0)
    val_ds = make_dataset(vx, vy, training=False, image_size=SIZE, batch_size=8)
    return train_ds, val_ds, CLASSES, ty


# ---------------------------------------------------------------------------
# evaluate.py additions
# ---------------------------------------------------------------------------
def test_short_name():
    assert short_name("Tomato___Early_blight") == "Tomato: Early blight"
    assert short_name("Corn_(maize)___Common_rust_") == "Corn (maize): Common rust"


def test_worst_from_arrays_orders_by_confidence_and_skips_correct():
    y = np.array([0, 1, 2, 0])
    p = np.array([[0.9, 0.05, 0.05],   # correct
                  [0.7, 0.2, 0.1],     # wrong, conf 0.7
                  [0.05, 0.9, 0.05],   # wrong, conf 0.9
                  [0.4, 0.6, 0.0]])    # wrong, conf 0.6
    worst = worst_from_arrays(y, p, k=2)
    assert list(worst["index"]) == [2, 1]
    assert list(worst["predicted"]) == [1, 0]
    assert worst["true_prob"].iloc[0] == pytest.approx(0.05)


class _FixedModel:
    """Returns pre-set probabilities batch by batch (stand-in for a Keras model)."""

    def __init__(self, probs, batch_size):
        self.probs, self.batch_size, self.calls = probs, batch_size, 0

    def __call__(self, images, training=False):
        assert training is False
        start = self.calls * self.batch_size
        self.calls += 1
        return self.probs[start:start + len(images)]


def test_worst_predictions_runs_the_model_and_keeps_k_images():
    rng = np.random.default_rng(1)
    y = np.arange(12) % 3
    probs = rng.dirichlet(np.ones(3), size=12).astype(np.float32)
    x = rng.integers(0, 256, size=(12, SIZE, SIZE, 3), dtype=np.uint8)
    ds = make_dataset(x, y, training=False, image_size=SIZE, batch_size=5)
    out = worst_predictions(_FixedModel(probs, 5), ds, k=3, class_names=CLASSES)
    expected = worst_from_arrays(y, probs, k=3)
    assert [r["index"] for r in out] == list(expected["index"])
    assert all(r["image"].shape == (SIZE, SIZE, 3) for r in out)
    assert out[0]["true_name"] == CLASSES[out[0]["true"]]
    assert out[0]["confidence"] >= out[-1]["confidence"]


def test_most_confused_pairs_flags_same_crop():
    cm = np.array([[5, 3, 1],
                   [0, 6, 0],
                   [2, 0, 4]])
    table = most_confused_pairs(cm, CLASSES, top=2)
    assert list(table["count"]) == [3, 2]
    assert table["same_crop"].tolist() == [True, False]  # corn->corn, tomato->corn
    assert table["share_of_true"].iloc[0] == pytest.approx(3 / 9)
    assert most_confused_pairs(np.diag([1, 2, 3]), CLASSES).empty


def test_plot_roc_curves_writes_png(tmp_path):
    rng = np.random.default_rng(0)
    y = np.arange(30) % 3
    p = rng.dirichlet(np.ones(3), size=30)
    path = plot_roc_curves(y, p, CLASSES, str(tmp_path / "roc.png"), highlight=2)
    assert os.path.getsize(path) > 0


@pytest.mark.parametrize("builder, layer", [(_flat_builder, "conv2"), (_nested_builder, "backbone")])
def test_grad_cam_shape_range_and_target_layer(builder, layer):
    keras.utils.set_random_seed(0)
    model = builder(_cfg(), 3)
    _, name = gradcam_model(model)
    assert name == layer  # last feature map, also through a nested backbone
    images = np.random.default_rng(0).random((4, SIZE, SIZE, 3)).astype(np.float32)
    cams = grad_cam(model, images)
    assert cams.shape == (4, SIZE, SIZE)
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6
    assert grad_cam(model, images, class_indices=[0, 1, 2, 0]).shape == (4, SIZE, SIZE)


def test_gradcam_model_rejects_a_model_without_feature_maps():
    inputs = keras.Input((4,))
    model = keras.Model(inputs, keras.layers.Dense(2, activation="softmax")(inputs))
    with pytest.raises(ValueError):
        gradcam_model(model)


def test_grad_cam_points_at_the_informative_region():
    """Class 1 is scored by overall brightness; only the top-left quarter is bright,
    so the heatmap for class 1 must sit on that quarter."""
    inputs = keras.Input((SIZE, SIZE, 3))
    fmap = keras.layers.Conv2D(1, 1, use_bias=False, kernel_initializer="ones", name="fmap")(inputs)
    score = keras.layers.GlobalAveragePooling2D()(fmap)
    logits = keras.layers.Concatenate()([score * 0.0, score])
    model = keras.Model(inputs, keras.layers.Softmax()(logits))
    images = np.zeros((1, SIZE, SIZE, 3), np.float32)
    images[:, : SIZE // 2, : SIZE // 2] = 0.8
    cam = grad_cam(model, images, class_indices=[1], layer_name="fmap")[0]
    assert cam[: SIZE // 2 - 1, : SIZE // 2 - 1].min() > 0.9
    assert cam[SIZE // 2 + 1:, SIZE // 2 + 1:].max() < 0.1


def test_leaf_mask_separates_green_leaf_from_grey_background():
    img = np.full((SIZE, SIZE, 3), 0.6, np.float32)   # grey backdrop
    img[4:12, 4:12] = [0.2, 0.6, 0.15]                 # green leaf
    img[6, 6] = [0.5, 0.35, 0.1]                       # brown lesion is leaf too
    mask = leaf_mask(img)
    assert mask.shape == (SIZE, SIZE)
    assert mask[4:12, 4:12].all() and mask.sum() == 64


def test_background_attention_arithmetic():
    masks = np.zeros((3, 4, 4), bool)
    masks[:, :2, :] = True                     # top half is leaf
    cams = np.zeros((3, 4, 4))
    cams[0, :2, :] = 1.0                       # all on the leaf
    cams[1, 2:, :] = 1.0                       # all on the background
    # image 2: all-zero heatmap
    table = background_attention(cams, masks)
    assert table["background_area"].tolist() == [0.5, 0.5, 0.5]
    assert table["background_share"].iloc[0] == 0 and table["ratio"].iloc[1] == pytest.approx(2.0)
    assert np.isnan(table["ratio"].iloc[2])


# ---------------------------------------------------------------------------
# error_analysis.py
# ---------------------------------------------------------------------------
def test_pick_gradcam_examples_mixes_classes():
    y = np.array([0, 0, 0, 1, 1, 2, 2, 0])
    p = np.eye(3)[[0, 0, 0, 1, 1, 2, 1, 2]] * 0.8 + 0.2 / 3
    correct, wrong = pick_gradcam_examples(y, p, n_correct=3, n_wrong=2)
    assert len(correct) == 3 and len({int(y[i]) for i in correct}) == 3
    assert sorted(wrong) == [6, 7]


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """One real tiny run through src.train.run, with weights saved."""
    root = tmp_path_factory.mktemp("exp")
    data = _data()
    result = run(_cfg(), author="test", config_file="base.yaml", data=data,
                 builder=_nested_builder, log_csv=None, curves_dir=str(root / "curves"),
                 runs_dir=str(root / "runs"), verbose=0)
    return root, result, data


def test_analyze_run_rebuilds_the_model_and_writes_every_output(trained_run):
    root, result, data = trained_run
    figures = root / "figures"
    summary = analyze_run(result["run_id"], runs_dir=str(root / "runs"), figures_dir=str(figures),
                          val_ds=data[1], builder=_nested_builder, n_attention=16)
    for key in ["confusion_matrix", "roc_curves", "top_confusions", "worst_predictions",
                "gradcam", "background_attention", "gradcam_corn", "summary_json", "summary_md"]:
        assert os.path.getsize(summary["paths"][key]) > 0, key
    assert os.path.dirname(summary["paths"]["gradcam"]) == str(figures / result["run_id"])
    # the reloaded weights reproduce the training-time validation score
    assert summary["val_macro_f1"] == pytest.approx(result["val_macro_f1"], abs=1e-4)
    att = pd.read_csv(summary["paths"]["background_attention"])
    assert (att["true_name"] == CLASSES[0]).sum() == summary["corn_rust_n"] > 0
    with open(summary["paths"]["summary_json"], encoding="utf-8") as f:
        assert json.load(f)["gradcam_layer"] == "backbone"
    assert "Corn Common rust" in open(summary["paths"]["summary_md"], encoding="utf-8").read()


def test_missing_weights_is_a_clear_error(trained_run, tmp_path):
    root, result, data = trained_run
    run_dir = tmp_path / "copy"
    run_dir.mkdir()
    for name in ["config.json", "val_metrics.json"]:
        (run_dir / name).write_text((root / "runs" / result["run_id"] / name).read_text())
    with pytest.raises(FileNotFoundError, match="Drive"):
        analyze_run(str(run_dir), figures_dir=str(tmp_path / "fig"), val_ds=data[1],
                    builder=_nested_builder)


def test_compare_background_and_run_listing(trained_run, tmp_path):
    root, result, _ = trained_run
    assert runs_with_weights(str(root / "runs")) == [result["run_id"]]
    rows = [{"run_id": "r1", "model": "model_a_scratch", "precision": "fp32", "val_macro_f1": 0.7,
             "background_ratio_mean": 1.3, "background_share_mean": 0.6, "corn_rust_recall": 0.9,
             "corn_rust_background_ratio_mean": 1.6},
            {"run_id": "r2", "model": "model_c_finetune", "precision": "fp32", "val_macro_f1": 0.9,
             "background_ratio_mean": 0.5, "background_share_mean": 0.2, "corn_rust_recall": 1.0,
             "corn_rust_background_ratio_mean": 0.4}]
    table = compare_background(rows, figures_dir=str(tmp_path))
    assert list(table["model"]) == ["model_a_scratch", "model_c_finetune"]
    md = open(tmp_path / "background_attention_by_model.md", encoding="utf-8").read()
    assert "Model A" in md and "Model C" in md


def test_rebuild_ignores_init_from(tmp_path):
    """A Model C run trained from Model B's weights rebuilds without that file."""
    import keras
    from src.config import load_config
    from src.error_analysis import rebuild_model
    from src.precision import PrecisionModel

    def tiny(cfg, num_classes):
        assert "init_from" not in cfg["model"]
        inputs = keras.Input((8, 8, 3))
        x = keras.layers.GlobalAveragePooling2D()(inputs)
        outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
        return PrecisionModel(inputs, outputs, precision=cfg["precision"]["mode"])

    cfg = load_config("base.yaml")
    cfg["model"]["init_from"] = "experiments/runs/missing/model.weights.h5"
    weights = str(tmp_path / "model.weights.h5")
    tiny({"model": {}, "precision": {"mode": "fp32"}}, 3).save_weights(weights)
    model = rebuild_model(cfg, 3, weights, builder=tiny)
    assert model.count_params() == 12
    assert cfg["model"]["init_from"]  # the caller's config is not changed
