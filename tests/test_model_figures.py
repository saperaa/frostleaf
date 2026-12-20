"""Tests for src/model_figures.py: hand counts per layer, tables and the drawing."""

import os

import pytest

from src.model_figures import build_models, draw_architectures, hand_count, layer_rows, layers_markdown


@pytest.fixture(scope="module")
def models():
    """Models A, B, C and the final C without pretrained weights."""
    return build_models()


def test_hand_counts_match_keras_for_every_layer(models):
    totals = {"A": (400_102, 399_142), "B": (23_665_574, 77_862),
              "C": (23_665_574, 15_031_334), "C final": (23_665_574, 22_119_462)}
    for name, model in models.items():
        rows = layer_rows(model)  # raises on any per-layer mismatch
        assert (sum(r["params"] for r in rows), sum(r["trains"] for r in rows)) == totals[name]


def test_hand_count_shows_the_arithmetic(models):
    assert hand_count(models["A"].get_layer("block1_conv")) == (896, "3·3·3·32 + 32")
    assert hand_count(models["B"].get_layer("classifier")) == (77_862, "2048·38 + 38")


def test_markdown_lists_every_layer(models):
    text = layers_markdown(models)
    assert "| `block4_pool` | MaxPooling2D | 10 × 10 × 256 |" in text
    for row in layer_rows(models["C"]):
        assert f"`{row['name']}`" in text
    assert "| `conv4_block1_1_conv` |" in text and "| frozen | frozen | trains |" in text


def test_drawing_is_written(models, tmp_path):
    path = draw_architectures(models, str(tmp_path / "figures" / "arch.png"))
    assert os.path.getsize(path) > 10_000
