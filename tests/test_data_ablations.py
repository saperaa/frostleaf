"""Checks for the data-side ablations (#21 class weights, #22 augmentation).

* each ablation config changes exactly ONE factor from base.yaml;
* with the augmentation ablation's settings, validation images are exactly the
  plain preprocessed images and training images are not augmented; with
  base.yaml's settings, only the training images change (augmentation stays
  train-only);
* class weights are computed from training labels only and give the smallest
  classes the largest weights.
"""

import numpy as np
import pytest

from src.config import load_config
from src.data import compute_class_weights, make_dataset, preprocess
from src.train import change_name


def _diff(a: dict, b: dict, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ between two nested config dicts."""
    keys = set(a) | set(b)
    out = []
    for k in sorted(keys):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            out += _diff(va, vb, f"{prefix}{k}.")
        elif va != vb:
            out.append(f"{prefix}{k}")
    return out


@pytest.mark.parametrize("name, key, value", [
    ("abl_classweights_off.yaml", "class_weights", False),
    ("abl_augmentation_none.yaml", "augmentation", []),
])
def test_ablation_config_changes_one_factor(name, key, value):
    base, cfg = load_config("base.yaml"), load_config(name)
    assert _diff(base, cfg) == [f"data.{key}"]
    assert cfg["data"][key] == value
    assert cfg["model"]["name"] == "model_c_finetune" and cfg["seed"] == 42


def test_ablation_run_ids_name_the_factor():
    assert change_name("abl_classweights_off.yaml") == "classweights_off"
    assert change_name("abl_augmentation_none.yaml") == "augmentation_none"


def _images(n=8, size=32):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(n, size, size, 3), dtype=np.uint8), np.arange(n) % 4


def _first_batch(ds):
    images, labels = next(iter(ds))
    return images.numpy(), labels.numpy()


@pytest.mark.parametrize("config", ["base.yaml", "abl_augmentation_none.yaml"])
def test_validation_pipeline_is_never_augmented(config):
    cfg = load_config(config)
    x, y = _images()
    expected = preprocess(x, image_size=32).numpy()
    val_ds = make_dataset(x, y, training=False, image_size=32, batch_size=len(y),
                          augmentation=cfg["data"]["augmentation"], seed=cfg["seed"])
    for _ in range(2):  # same images every epoch
        images, labels = _first_batch(val_ds)
        np.testing.assert_array_equal(labels, y)
        np.testing.assert_allclose(images, expected, atol=1e-6)


def test_augmentation_none_leaves_training_images_unchanged():
    cfg = load_config("abl_augmentation_none.yaml")
    x, y = _images()
    train_ds = make_dataset(x, y, training=True, image_size=32, batch_size=len(y),
                            augmentation=cfg["data"]["augmentation"], seed=cfg["seed"],
                            shuffle=False)
    images, _ = _first_batch(train_ds)
    np.testing.assert_allclose(images, preprocess(x, image_size=32).numpy(), atol=1e-6)


def test_base_augmentation_changes_training_images_only():
    cfg = load_config("base.yaml")
    assert cfg["data"]["augmentation"] == ["flip", "rotate"]
    x, y = _images()
    train_ds = make_dataset(x, y, training=True, image_size=32, batch_size=len(y),
                            augmentation=cfg["data"]["augmentation"], seed=cfg["seed"],
                            shuffle=False)
    images, _ = _first_batch(train_ds)
    assert not np.allclose(images, preprocess(x, image_size=32).numpy(), atol=1e-3)
    assert images.min() >= -1e-6 and images.max() <= 1 + 1e-6  # still in [0, 1]


def test_class_weights_favour_the_smallest_classes():
    labels = np.array([0] * 100 + [1] * 10 + [2] * 50)
    weights = compute_class_weights(labels)
    assert max(weights, key=weights.get) == 1 and min(weights, key=weights.get) == 0
    # balanced: every class then carries the same total weight
    totals = [weights[c] * np.sum(labels == c) for c in weights]
    assert np.allclose(totals, totals[0])
