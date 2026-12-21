"""Tests for src/optimize.py on a small model (no data, no downloads)."""

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from src.optimize import (  # noqa: E402
    TFLiteModel,
    convert_to_tflite,
    median_latency_ms,
    results_markdown,
    score,
)


@pytest.fixture(scope="module")
def small_model():
    """A model with enough weights (about 200k) for the size differences to show."""
    keras.utils.set_random_seed(0)
    return keras.Sequential([
        keras.Input((16, 16, 3)),
        keras.layers.Conv2D(8, 3, activation="relu"),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(5, activation="softmax"),
    ])


@pytest.fixture(scope="module")
def flatbuffers(small_model):
    return {mode: convert_to_tflite(small_model, mode) for mode in ("fp32", "fp16", "int8")}


def test_quantized_files_are_smaller(flatbuffers):
    fp32, fp16, int8 = (len(flatbuffers[m]) for m in ("fp32", "fp16", "int8"))
    assert fp16 < 0.6 * fp32
    assert int8 < 0.35 * fp32


def test_tflite_matches_keras(small_model, flatbuffers):
    x = np.random.default_rng(0).random((4, 16, 16, 3), dtype=np.float32)
    ref = small_model.predict_on_batch(x)
    for mode, tol in (("fp32", 1e-5), ("fp16", 1e-2), ("int8", 5e-2)):
        out = TFLiteModel(flatbuffers[mode], threads=1).predict(x)
        assert out.shape == ref.shape
        np.testing.assert_allclose(out, ref, atol=tol)


def test_tflite_model_handles_changing_batch_size(flatbuffers):
    model = TFLiteModel(flatbuffers["fp32"], threads=1)
    assert model.predict(np.zeros((3, 16, 16, 3), np.float32)).shape == (3, 5)
    assert model.predict(np.zeros((1, 16, 16, 3), np.float32)).shape == (1, 5)


def test_unknown_mode_is_refused(small_model):
    with pytest.raises(ValueError):
        convert_to_tflite(small_model, "int4")


def test_median_latency_counts_calls():
    calls = []
    ms = median_latency_ms(lambda b: calls.append(b.shape), np.zeros((2, 2, 3)), repeats=7, warmup=2)
    assert len(calls) == 9 and calls[0] == (1, 2, 2, 3)
    assert ms >= 0


def test_score_and_agreement():
    out = score(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), np.array([0, 1, 1, 2]))
    assert out["accuracy"] == pytest.approx(0.75)
    assert out["agreement_with_keras"] == pytest.approx(0.75)
    assert "agreement_with_keras" not in score(np.array([0, 1]), np.array([0, 1]))


def test_results_markdown_is_relative_to_keras():
    rows = [
        {"variant": "keras_fp32", "size_mb": 100.0, "latency_ms": 40.0, "macro_f1": 0.98, "accuracy": 0.99},
        {"variant": "tflite_int8", "size_mb": 25.0, "latency_ms": 10.0, "macro_f1": 0.97,
         "accuracy": 0.98, "agreement_with_keras": 0.995},
    ]
    meta = {"run": "r", "n_images": 1000, "repeats": 50, "cpu": "x86_64", "threads": 2}
    md = results_markdown(rows, meta)
    assert "| keras_fp32 | 100.0 | 1.00x | 40.0 | 1.00x | 0.9800 | 0.9900 | reference |" in md
    assert "| tflite_int8 | 25.0 | 0.25x | 10.0 | 4.00x | 0.9700 | 0.9800 | 99.50% |" in md
