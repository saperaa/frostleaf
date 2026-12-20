"""Tests for src/predict.py and the Gradio app (#29) on a tiny trained run; no PlantVillage needed."""

import json
import os

import keras
import numpy as np
import pytest
from PIL import Image

from src.config import load_config
from src.data import make_dataset, preprocess
from src.precision import PrecisionModel
from src.predict import Predictor, main, overlay, resolve_model_dir
from src.train import run

SIZE = 16
CLASSES = ["Corn_(maize)___Common_rust_", "Corn_(maize)___healthy", "Tomato___Early_blight",
           "Tomato___healthy"]


def _builder(cfg, num_classes):
    """Model C-like: nested backbone (for Grad-CAM) + softmax head."""
    bi = keras.Input((SIZE, SIZE, 3))
    bx = keras.layers.Conv2D(4, 3, padding="same", activation="relu")(bi)
    backbone = keras.Model(bi, bx, name="backbone")
    inputs = keras.Input((SIZE, SIZE, 3))
    x = backbone(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return PrecisionModel(inputs, outputs, precision=cfg["precision"]["mode"])


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A run folder (config.json, val_metrics.json, weights) from a 1-epoch tiny run."""
    tmp = tmp_path_factory.mktemp("predict")
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    y = np.arange(32) % len(CLASSES)
    x = rng.integers(0, 256, size=(32, SIZE, SIZE, 3), dtype=np.uint8)
    train_ds = make_dataset(x, y, training=True, image_size=SIZE, batch_size=8, seed=0)
    val_ds = make_dataset(x, y, training=False, image_size=SIZE, batch_size=8)
    cfg = load_config("base.yaml")
    cfg["data"]["image_size"] = SIZE
    cfg["train"].update({"epochs": 1, "batch_size": 8, "lr": 1e-3})
    out = run(cfg, author="test", config_file="final.yaml", data=(train_ds, val_ds, CLASSES, y),
              builder=_builder, log_csv=None, curves_dir=str(tmp / "curves"),
              runs_dir=str(tmp / "runs"), verbose=0)
    return out["paths"]["run_dir"]


@pytest.fixture(scope="module")
def predictor(run_dir):
    return Predictor(run_dir, builder=_builder)


@pytest.fixture
def leaf_png(tmp_path):
    """A 40 x 30 PNG file (not the model's input size, so resizing is exercised)."""
    pixels = np.random.default_rng(3).integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    path = tmp_path / "leaf.png"
    Image.fromarray(pixels).save(path)
    return str(path), pixels


def test_loads_class_names_and_image_size_from_the_run(predictor):
    assert predictor.class_names == CLASSES
    assert predictor.image_size == SIZE
    assert predictor.model_size_mb is not None and predictor.model_size_mb > 0


def test_top3_is_sorted_and_matches_the_full_distribution(predictor, leaf_png):
    path, _ = leaf_png
    result = predictor.predict(path, top_k=3)
    names = [n for n, _ in result["top"]]
    probs = np.array([p for _, p in result["top"]])
    assert len(result["top"]) == 3 and len(set(names)) == 3
    assert set(names) <= set(CLASSES)
    assert np.all(np.diff(probs) <= 0)
    full = predictor.probabilities(path)
    assert full.sum() == pytest.approx(1.0, abs=1e-5)
    assert probs[0] == pytest.approx(full.max(), abs=1e-6)
    assert result["inference_ms"] >= 0


def test_uses_the_training_preprocessing(predictor, leaf_png):
    """File path, file bytes and a decoded array give the same input as src.data.preprocess."""
    path, pixels = leaf_png
    expected = np.asarray(preprocess(pixels, SIZE))
    with open(path, "rb") as f:
        data = f.read()
    for source in (path, data, pixels):
        np.testing.assert_allclose(predictor.load_image(source), expected, atol=1e-6)


def test_accepts_rgba_greyscale_and_float_arrays(predictor, leaf_png):
    _, pixels = leaf_png
    rgba = np.concatenate([pixels, np.full(pixels.shape[:2] + (1,), 255, np.uint8)], axis=-1)
    np.testing.assert_allclose(predictor.load_image(rgba), predictor.load_image(pixels), atol=1e-6)
    assert predictor.load_image(pixels[..., 0]).shape == (SIZE, SIZE, 3)
    np.testing.assert_allclose(predictor.load_image(pixels / 255.0), predictor.load_image(pixels),
                               atol=1 / 255 + 1e-6)
    with pytest.raises(ValueError):
        predictor.load_image(np.zeros((4, 4, 5), np.uint8))


def test_gradcam_and_overlay(predictor, leaf_png):
    path, _ = leaf_png
    image, cam = predictor.gradcam(path)
    assert image.shape == (SIZE, SIZE, 3) and cam.shape == (SIZE, SIZE)
    assert cam.min() >= 0 and cam.max() <= 1
    mixed = overlay(image, cam)
    assert mixed.dtype == np.uint8 and mixed.shape == (SIZE, SIZE, 3)


def test_missing_model_folder_explains_what_to_copy(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.json"):
        Predictor(str(tmp_path / "nothing"))


def test_model_dir_from_environment(monkeypatch):
    monkeypatch.setenv("FROSTLEAF_MODEL_DIR", "/some/where")
    assert resolve_model_dir() == "/some/where"
    assert resolve_model_dir("explicit") == "explicit"


def test_cli_prints_top3_and_saves_gradcam(run_dir, leaf_png, tmp_path, capsys, monkeypatch):
    import src.error_analysis as ea

    real = ea.rebuild_model
    monkeypatch.setattr(ea, "rebuild_model", lambda cfg, n, w, builder=None: real(cfg, n, w, _builder))
    path, _ = leaf_png
    cam_path = str(tmp_path / "cam.png")
    main([path, "--model-dir", run_dir, "--json", "--gradcam", cam_path])
    result = json.loads(capsys.readouterr().out)
    assert len(result["top"]) == 3 and os.path.isfile(cam_path)
    main([path, "--model-dir", run_dir])
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("1. ") and "inference" in out


def test_gradio_callback_and_app(predictor, leaf_png):
    pytest.importorskip("gradio")
    from app.app import build_demo, classify

    _, pixels = leaf_png
    labels, heat, info = classify(predictor, pixels)
    assert len(labels) == 3 and sum(labels.values()) <= 1.0 + 1e-5  # top-3 of 4 classes
    assert heat.shape == (SIZE, SIZE, 3) and "Grad-CAM" in info
    assert classify(predictor, None)[0] == {}
    demo = build_demo(predictor)
    assert demo is not None


def test_fresh_copy_uses_the_first_final_run_and_its_release_weights(monkeypatch, tmp_path):
    """With an empty models/final, the seed-42 run folder and its release URL are used."""
    import urllib.request

    import src.predict as predict_module

    final, runs = tmp_path / "models" / "final", tmp_path / "experiments" / "runs"
    os.makedirs(final)
    os.makedirs(runs / "run42")
    (final / "weights.json").write_text('{"run42": "https://example.com/w.h5"}')
    (runs / "run42" / "config.json").write_text("{}")
    monkeypatch.delenv("FROSTLEAF_MODEL_DIR", raising=False)
    monkeypatch.delenv("FROSTLEAF_WEIGHTS_URL", raising=False)
    monkeypatch.setattr(predict_module, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(predict_module, "DEFAULT_MODEL_DIR", str(final))
    monkeypatch.setattr(predict_module, "WEIGHTS_MANIFEST", str(final / "weights.json"))
    asked = []
    monkeypatch.setattr(urllib.request, "urlretrieve", lambda url, path: asked.append((url, path)))
    chosen = resolve_model_dir()
    assert chosen == str(runs / "run42")
    path = predict_module._ensure_weights(chosen)
    assert asked == [("https://example.com/w.h5", path)]


def test_benchmark_times_the_requested_number_of_calls(monkeypatch):
    """The warm-up call is left out of the statistics."""
    times = iter([500.0, 10.0, 30.0, 20.0])
    predictor = Predictor(model=object(), class_names=["a"], cfg={"data": {"image_size": 8}})
    monkeypatch.setattr(predictor, "predict", lambda image: {"inference_ms": next(times)})
    assert predictor.benchmark("leaf.jpg", 3) == {"runs": 3, "median_ms": 20.0, "min_ms": 10.0, "max_ms": 30.0}
