"""Baselines and neural architectures.

Owners: Tech Lead (baselines) and Model Architect (Models A, B, C).

Every network is built as a `src.precision.PrecisionModel`, so the same
architecture can be trained in fp32, bf16_rtn or bf16_sr by changing the config.

Models (spec 3.4, image track):
* Model A: custom CNN trained from scratch (larger LR, e.g. 1e-3).
* Model B: ResNet-50 (ImageNet weights) frozen + new classifier head.
* Model C: Model B with the last block unfrozen, small LR (e.g. 1e-5).
  Start from Model B's trained weights (head included).
  Keep BatchNorm layers in inference mode (training=False) while fine-tuning.

For each model the report needs: architecture diagram, output shape per layer,
hand-computed parameter counts checked against model.summary(), and a one- or
two-sentence justification for every design choice.
"""

from __future__ import annotations

import functools
import os

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def majority_class_baseline(train_labels) -> DummyClassifier:
    """Trivial baseline: always predict the most frequent training class.

    Args:
        train_labels: integer class labels of the TRAIN split.

    Returns:
        A fitted scikit-learn ``DummyClassifier``. It ignores its input, so any
        2-D array with one row per sample can be passed to ``predict_proba``.
    """
    train_labels = np.asarray(train_labels)
    model = DummyClassifier(strategy="most_frequent")
    model.fit(np.zeros((train_labels.size, 1)), train_labels)
    return model


def logistic_regression_baseline(
    train_features, train_labels, max_iter: int = 300, seed: int = 42
) -> Pipeline:
    """Simple learned baseline: standardise, then multinomial logistic regression.

    The scaler is inside the pipeline, so it is fitted on the training split
    only and re-applied unchanged to validation and test (no leakage).
    ``class_weight="balanced"`` counters class imbalance.

    Args:
        train_features: TRAIN features, shape (N, D), e.g. flattened 32x32x3 pixels.
        train_labels: integer class labels of the TRAIN split, shape (N,).
        max_iter: maximum L-BFGS iterations.
        seed: random seed.

    Returns:
        The fitted scikit-learn ``Pipeline``.
    """
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=max_iter, random_state=seed),
    )
    model.fit(np.asarray(train_features), np.asarray(train_labels))
    return model


def full_width_proba(model, features, num_classes: int) -> np.ndarray:
    """Return predicted probabilities with one column per class index.

    scikit-learn only creates columns for classes seen in training; this puts
    them back at their class index (unseen classes get probability 0), so the
    output always has shape (N, num_classes) as ``src.evaluate.evaluate`` expects.
    """
    proba = model.predict_proba(features)
    out = np.zeros((proba.shape[0], num_classes), dtype=np.float64)
    out[:, np.asarray(model.classes_, dtype=int)] = proba
    return out


# ---------------------------------------------------------------------------
# Neural networks (Models A, B, C)
#
# Contract with src/train.py: build_model_*(cfg, num_classes) returns an
# UNCOMPILED PrecisionModel whose precision, weight_decay and decay_mode come
# from cfg["precision"]. Inputs are images already resized to
# cfg["data"]["image_size"] and scaled to [0, 1] by src.data.preprocess.
# Every model reports per-group freeze metrics for "backbone" and "head".
# ---------------------------------------------------------------------------

# ImageNet channel means (B, G, R) that ResNet-50's "caffe" preprocessing
# subtracts, as in keras.applications.resnet50.preprocess_input.
_IMAGENET_BGR_MEAN = (103.939, 116.779, 123.68)

# ResNet-50 stages from the top; Model C unfreezes the first N of them.
_RESNET_STAGES_FROM_TOP = ("conv5_", "conv4_", "conv3_", "conv2_")


def _keras():
    """Import Keras lazily so the baselines above work without TensorFlow."""
    import keras

    return keras


def _precision_kwargs(cfg: dict, groups: dict) -> dict:
    """PrecisionModel keyword arguments from ``cfg["precision"]`` and ``cfg["seed"]``."""
    p = cfg.get("precision", {})
    return {
        "precision": p.get("mode", "fp32"),
        "weight_decay": float(p.get("weight_decay", 0.0)),
        "decay_mode": p.get("decay_mode", "fused"),
        "rounding_seed": int(cfg.get("seed", 0)),
        "variable_groups": groups,
    }


def _image_shape(cfg: dict) -> tuple[int, int, int]:
    """(size, size, 3) from ``cfg["data"]["image_size"]``."""
    size = int(cfg["data"]["image_size"])
    return (size, size, 3)


def _classifier_head(x, cfg: dict, num_classes: int):
    """GAP -> Dropout -> Dense softmax; returns (outputs, dense layer).

    The Dense layer computes in float32 even under the ``mixed`` policy, so
    the softmax and the loss stay numerically stable.
    """
    keras = _keras()
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(float(cfg["model"]["dropout"]), name="dropout")(x)
    dense = keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="classifier")
    return dense(x), dense


def build_model_a_scratch(cfg: dict, num_classes: int):
    """Model A: custom CNN trained from scratch, as in report/model_a_design.md.

    Four blocks of Conv 3x3 (32, 64, 128, 256 filters, He-normal) ->
    BatchNorm -> ReLU -> MaxPool 2x2, then GAP -> Dropout -> Dense softmax.
    400,102 parameters for 38 classes at any image size.

    Args:
        cfg: merged config; uses data.image_size, model.dropout, precision.*, seed.
        num_classes: number of output classes.

    Returns:
        Uncompiled ``PrecisionModel`` named ``model_a_scratch``.
    """
    keras = _keras()
    from src.precision import PrecisionModel

    inputs = keras.Input(shape=_image_shape(cfg), name="image")
    x = inputs  # src.data.preprocess already scales to [0, 1]; no Rescaling layer
    features = []
    for i, filters in enumerate((32, 64, 128, 256), start=1):
        conv = keras.layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal",
                                   name=f"block{i}_conv")
        bn = keras.layers.BatchNormalization(name=f"block{i}_bn")
        x = bn(conv(x))
        x = keras.layers.Activation("relu", name=f"block{i}_relu")(x)
        x = keras.layers.MaxPooling2D(2, name=f"block{i}_pool")(x)
        features += [conv, bn]
    outputs, head = _classifier_head(x, cfg, num_classes)
    return PrecisionModel(inputs, outputs, name="model_a_scratch",
                          **_precision_kwargs(cfg, {"backbone": features, "head": [head]}))


@functools.cache
def _resnet_preprocess_layer():
    """Return the ResNetPreprocess layer class.

    Defined inside a function so that importing src.models (e.g. for the
    baselines) does not import TensorFlow; cached so the class is created and
    registered for saving only once.
    """
    keras = _keras()

    @keras.saving.register_keras_serializable(package="frostleaf")
    class ResNetPreprocess(keras.layers.Layer):
        """[0, 1] RGB -> ResNet-50 "caffe" input: x255, RGB->BGR, minus ImageNet mean.

        Same result as ``keras.applications.resnet50.preprocess_input(255 * x)``,
        as one named, parameter-free layer. Kept in float32 under the ``mixed``
        policy: in bf16, pixel values above 128 would lose their fractional part.
        """

        def __init__(self, **kwargs):
            """Create the layer (always float32)."""
            kwargs["dtype"] = "float32"
            super().__init__(**kwargs)

        def call(self, inputs):
            """Apply the preprocessing to a batch of [0, 1] RGB images."""
            ops = keras.ops
            bgr = ops.flip(ops.cast(inputs, "float32") * 255.0, axis=-1)
            return bgr - ops.convert_to_tensor(_IMAGENET_BGR_MEAN, dtype="float32")

    return ResNetPreprocess


def _resnet_transfer_model(cfg: dict, num_classes: int, unfreeze_stages: int, name: str):
    """ResNet-50 base (ImageNet) + new head, with the top ``unfreeze_stages`` trainable.

    The base is always called with ``training=False``, so every BatchNorm
    layer normalises with the ImageNet moving statistics and never updates
    them (src/precision.py makes Keras 3 honour this flag inside fit()).
    BatchNorm gamma/beta stay frozen too; only convolutions in the unfrozen
    stages and the head train.

    ``cfg["model"]["weights"]`` (default ``"imagenet"``) can be set to None to
    build without downloading weights (unit tests).
    """
    keras = _keras()
    from src.precision import PrecisionModel

    if not 0 <= unfreeze_stages <= len(_RESNET_STAGES_FROM_TOP):
        raise ValueError(f"unfreeze_blocks must be 0..{len(_RESNET_STAGES_FROM_TOP)}, "
                         f"got {unfreeze_stages}")
    shape = _image_shape(cfg)
    base = keras.applications.ResNet50(include_top=False, input_shape=shape,
                                       weights=cfg["model"].get("weights", "imagenet"))
    prefixes = _RESNET_STAGES_FROM_TOP[:unfreeze_stages]
    base.trainable = unfreeze_stages > 0
    for layer in base.layers:
        layer.trainable = (
            unfreeze_stages > 0
            and layer.name.startswith(prefixes)
            and not isinstance(layer, keras.layers.BatchNormalization)
        )

    inputs = keras.Input(shape=shape, name="image")
    x = _resnet_preprocess_layer()(name="resnet_preprocess")(inputs)
    x = base(x, training=False)  # BatchNorm in inference mode, always
    outputs, head = _classifier_head(x, cfg, num_classes)
    model = PrecisionModel(inputs, outputs, name=name,
                           **_precision_kwargs(cfg, {"backbone": [base], "head": [head]}))

    init_from = cfg["model"].get("init_from")
    if init_from:
        from src.config import PROJECT_ROOT

        path = init_from if os.path.isabs(init_from) else os.path.join(PROJECT_ROOT, init_from)
        if not os.path.exists(path):
            raise FileNotFoundError(f"model.init_from: no weights file at {path}")
        model.load_weights(path)  # same layers as Model B, so B's weights load 1:1
    return model


def build_model_b_frozen(cfg: dict, num_classes: int):
    """Model B: frozen ResNet-50 (ImageNet weights) + new classifier head.

    Only the head trains (2048 x num_classes + num_classes weights: 77,862 for
    38 classes). The base runs in inference mode, so it is a fixed feature
    extractor.

    Args:
        cfg: merged config; uses data.image_size, model.dropout,
            model.weights, precision.*, seed.
        num_classes: number of output classes.

    Returns:
        Uncompiled ``PrecisionModel`` named ``model_b_frozen``.
    """
    return _resnet_transfer_model(cfg, num_classes, unfreeze_stages=0, name="model_b_frozen")


def build_model_c_finetune(cfg: dict, num_classes: int):
    """Model C: Model B with the top ResNet-50 stage(s) unfrozen for fine-tuning.

    ``model.unfreeze_blocks`` (default 1) is how many stages from the top
    train: 1 = conv5 (the last block), 2 = conv4 + conv5 (#18 ablation).
    ``model.unfreeze_last_block: false`` with no ``unfreeze_blocks`` gives 0,
    i.e. Model B. BatchNorm stays in inference mode with frozen gamma/beta.

    ``model.init_from`` (optional): path to a Model B ``model.weights.h5``
    (e.g. from experiments/runs/<run_id>/). The spec starts Model C from
    Model B's trained weights, head included; without it the head starts
    random.

    Args:
        cfg: merged config; uses data.image_size, model.dropout,
            model.unfreeze_blocks / model.unfreeze_last_block, model.weights,
            model.init_from, precision.*, seed.
        num_classes: number of output classes.

    Returns:
        Uncompiled ``PrecisionModel`` named ``model_c_finetune``.
    """
    m = cfg["model"]
    default = 1 if m.get("unfreeze_last_block", True) else 0
    stages = int(m.get("unfreeze_blocks", default))
    return _resnet_transfer_model(cfg, num_classes, unfreeze_stages=stages, name="model_c_finetune")
