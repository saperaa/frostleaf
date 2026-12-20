"""Metrics and error analysis: every number in the project is computed here.

Owner: Evaluation & Deployment Engineer.

`evaluate()` scores one set of predictions: accuracy, macro-F1 (primary
metric), per-class precision/recall/F1/support, the confusion matrix and
one-vs-rest ROC-AUC per class plus its macro average. It takes labels and
probabilities rather than a model, so baselines (scikit-learn) and Keras
models are scored by exactly the same code.

Classes absent from the evaluated set (common on PlantDoc, which covers only
some PlantVillage classes) are handled explicitly:
* macro-F1 averages over the classes that occur in `y_true`, so a class the
  set cannot test does not count as a zero;
* ROC-AUC is skipped for a class with no positive (or no negative) sample,
  and the skipped classes are listed in the result.

Error analysis (Phase 3, #25), used by src/error_analysis.py for every
trained model:
* `plot_roc_curves`: one-vs-rest ROC curves, worst classes highlighted;
* `most_confused_pairs`: the largest off-diagonal confusions, flagged when
  both classes are the same crop (EDA finding 5: look-alike diseases);
* `worst_predictions`: the k most confidently wrong validation images;
* `grad_cam` (Selvaraju et al. 2017): where in the image the model looks for
  a class; works for flat models (Model A) and for a nested backbone such as
  ResNet-50 in Models B and C;
* `leaf_mask` and `background_attention`: how much of the Grad-CAM mass
  falls on the plain background instead of the leaf (EDA finding 6: the
  background brightness differs between classes, a possible shortcut).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def _check_inputs(y_true, y_prob, class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes and label range; return (y_true, y_prob) as numpy arrays.

    Args:
        y_true: integer class indices, shape (N,).
        y_prob: predicted probabilities, shape (N, K).
        class_names: K class names, index i names column i of `y_prob`.

    Raises:
        ValueError: on empty input, mismatched shapes or out-of-range labels.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_classes = len(class_names)
    if y_true.size == 0:
        raise ValueError("y_true is empty")
    if y_prob.ndim != 2 or y_prob.shape != (y_true.size, n_classes):
        raise ValueError(
            f"y_prob must have shape (N, K) = ({y_true.size}, {n_classes}), got {y_prob.shape}"
        )
    if y_true.min() < 0 or y_true.max() >= n_classes:
        raise ValueError(f"labels must be in [0, {n_classes - 1}]")
    return y_true, y_prob


def evaluate(y_true, y_prob, class_names: list[str]) -> dict:
    """Compute the full metric set for one set of predictions.

    Args:
        y_true: true class indices, shape (N,).
        y_prob: predicted class probabilities, shape (N, K) with K =
            len(class_names) (38 for PlantVillage). The predicted class is the
            argmax of each row.
        class_names: names of the K classes, in column order.

    Returns:
        A dictionary with
        * ``accuracy`` and ``macro_f1`` (primary metric; mean F1 over the
          classes present in ``y_true``),
        * ``per_class``: ``{name: {precision, recall, f1, support, roc_auc}}``
          for all K classes (recall, F1 and AUC are NaN for absent classes),
        * ``confusion_matrix``: K x K counts, rows = true, columns = predicted,
        * ``roc_auc_per_class``: one-vs-rest AUC for every class it is
          defined for, and ``roc_auc_macro``: their mean (NaN if none),
        * ``auc_skipped_classes``: classes whose AUC is undefined because the
          set has no positive or no negative sample for them,
        * ``absent_classes``: classes with zero support, ``n_samples``.
    """
    y_true, y_prob = _check_inputs(y_true, y_prob, class_names)
    n_classes = len(class_names)
    all_labels = np.arange(n_classes)
    y_pred = y_prob.argmax(axis=1)

    support = np.bincount(y_true, minlength=n_classes)
    present = all_labels[support > 0]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, average=None, zero_division=0
    )
    recall = np.where(support > 0, recall, np.nan)
    f1 = np.where(support > 0, f1, np.nan)

    auc = np.full(n_classes, np.nan)
    skipped = []
    for k in all_labels:
        positives = support[k]
        if positives == 0 or positives == y_true.size:
            skipped.append(class_names[k])
            continue
        auc[k] = roc_auc_score((y_true == k).astype(int), y_prob[:, k])

    per_class = {
        name: {
            "precision": float(precision[k]),
            "recall": float(recall[k]),
            "f1": float(f1[k]),
            "support": int(support[k]),
            "roc_auc": float(auc[k]),
        }
        for k, name in enumerate(class_names)
    }
    computed_auc = auc[~np.isnan(auc)]

    return {
        "n_samples": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1[present])),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=all_labels),
        "roc_auc_per_class": {
            class_names[k]: float(auc[k]) for k in all_labels if not np.isnan(auc[k])
        },
        "roc_auc_macro": float(computed_auc.mean()) if computed_auc.size else float("nan"),
        "auc_skipped_classes": skipped,
        "absent_classes": [class_names[k] for k in all_labels if support[k] == 0],
    }


def normalize_rows(cm) -> np.ndarray:
    """Divide each confusion-matrix row by its total, so the diagonal is recall.

    Rows with no samples (a class absent from the set) become all-NaN rather
    than dividing by zero.
    """
    cm = np.asarray(cm, dtype=np.float64)
    totals = cm.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(totals > 0, cm / totals, np.nan)


def plot_confusion_matrix(cm, class_names: list[str], path: str) -> str:
    """Save a row-normalised confusion-matrix heatmap (each row shows recall).

    Readable at 38 classes: the figure grows with the class count, every
    class name is printed on both axes, and each non-zero cell carries its
    percentage. Absent classes (empty rows) are drawn grey.

    Args:
        cm: K x K confusion matrix of counts (rows = true, columns = predicted),
            e.g. ``evaluate(...)["confusion_matrix"]``.
        class_names: the K class names, in row/column order.
        path: output image file (PNG recommended); parent folders are created.

    Returns:
        The path written.
    """
    norm = normalize_rows(cm)
    n = len(class_names)
    if norm.shape != (n, n):
        raise ValueError(f"cm must be {n} x {n}, got {norm.shape}")

    size = max(6.0, 0.32 * n + 3.0)
    fig = Figure(figsize=(size, size))
    ax = fig.add_subplot()
    masked = np.ma.masked_invalid(norm)
    cmap = _heatmap_cmap()
    image = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="fraction of true class")

    font = 9 if n <= 15 else 6
    ax.set_xticks(np.arange(n), labels=class_names, rotation=90, fontsize=font)
    ax.set_yticks(np.arange(n), labels=class_names, fontsize=font)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix (row-normalised: diagonal = recall)")

    for i in range(n):
        for j in range(n):
            value = norm[i, j]
            if np.isnan(value) or value == 0:
                continue
            ax.text(
                j, i, f"{100 * value:.0f}", ha="center", va="center",
                fontsize=font - 1, color="white" if value > 0.5 else "black",
            )

    fig.tight_layout()
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fig.savefig(path, dpi=200)
    return path


def _heatmap_cmap():
    """Return a white-to-blue colormap that draws NaN (absent-class) cells grey."""
    from matplotlib import colormaps

    return colormaps["Blues"].with_extremes(bad="lightgrey")


def _save(fig: Figure, path: str, dpi: int = 150) -> str:
    """Save a figure, creating parent folders, and return the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return path


def short_name(name: str) -> str:
    """``Tomato___Early_blight`` -> ``Tomato: Early blight`` for figure labels."""
    plant, _, disease = name.partition("___")
    plant = plant.replace("_", " ").replace(",", "")
    return f"{plant}: {disease.replace('_', ' ').strip()}" if disease else name


def crop_of(name: str) -> str:
    """The crop part of a PlantVillage class name (before ``___``)."""
    return name.split("___")[0]


# ---------------------------------------------------------------------------
# ROC curves and confusions
# ---------------------------------------------------------------------------
def plot_roc_curves(y_true, y_prob, class_names: list[str], path: str, highlight: int = 5,
                    log_x: bool = False) -> str:
    """Save one-vs-rest ROC curves of every class on one plot.

    With 38 classes most curves hug the top-left corner, so all of them are
    drawn thin and grey and the ``highlight`` classes with the LOWEST AUC are
    drawn in colour with their AUC in the legend. The title gives the macro
    AUC. Classes whose AUC is undefined (no positive or no negative sample)
    are skipped, as in ``evaluate``.

    Args:
        y_true: true class indices, shape (N,).
        y_prob: predicted probabilities, shape (N, K).
        class_names: the K class names.
        path: output image file.
        highlight: how many of the worst classes to colour.
        log_x: logarithmic false-positive axis from 1e-4, which separates the
            curves of a model whose AUCs are all close to 1.

    Returns:
        The path written.
    """
    y_true, y_prob = _check_inputs(y_true, y_prob, class_names)
    digits = 4 if log_x else 3
    curves = {}
    for k, name in enumerate(class_names):
        positives = int(np.sum(y_true == k))
        if positives == 0 or positives == y_true.size:
            continue
        fpr, tpr, _ = roc_curve((y_true == k).astype(int), y_prob[:, k])
        curves[name] = (fpr, tpr, roc_auc_score((y_true == k).astype(int), y_prob[:, k]))
    if not curves:
        raise ValueError("ROC is undefined for every class (need positives and negatives)")

    worst = sorted(curves, key=lambda n: curves[n][2])[:highlight]
    fig = Figure(figsize=(7, 6))
    ax = fig.add_subplot()
    for name, (fpr, tpr, _) in curves.items():
        if name not in worst:
            ax.plot(fpr, tpr, color="#B8BCC4", linewidth=0.7, alpha=0.8)
    colors = ["#D62728", "#FF7F0E", "#9467BD", "#1F77B4", "#2CA02C", "#8C564B", "#E377C2"]
    for i, name in enumerate(worst):
        fpr, tpr, auc = curves[name]
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=1.8,
                label=f"{short_name(name)} (AUC {auc:.{digits}f})")
    chance = np.linspace(0, 1, 2001)
    ax.plot(chance, chance, color="black", linestyle=":", linewidth=0.8)
    macro = float(np.mean([c[2] for c in curves.values()]))
    if log_x:
        ax.set_xscale("log")
    ax.set_xlim(1e-4 if log_x else 0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (log scale)" if log_x else "False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"One-vs-rest ROC, {len(curves)} classes (macro AUC {macro:.{digits}f})\n"
                 f"grey = other classes; coloured = {len(worst)} lowest AUC", fontsize=10)
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def most_confused_pairs(cm, class_names: list[str], top: int = 10) -> pd.DataFrame:
    """The largest off-diagonal cells of a confusion matrix.

    Args:
        cm: K x K counts, rows = true, columns = predicted.
        class_names: the K class names.
        top: how many pairs to return.

    Returns:
        DataFrame with ``true``, ``predicted``, ``count``, ``share_of_true``
        (count / images of the true class) and ``same_crop`` (both classes are
        diseases of the same crop, the look-alike case from the EDA), sorted
        by count, largest first. Empty when there are no errors.
    """
    cm = np.asarray(cm)
    rows = []
    for i, j in zip(*np.nonzero(cm)):
        if i == j:
            continue
        total = cm[i].sum()
        rows.append({
            "true": class_names[i],
            "predicted": class_names[j],
            "count": int(cm[i, j]),
            "share_of_true": float(cm[i, j] / total) if total else float("nan"),
            "same_crop": crop_of(class_names[i]) == crop_of(class_names[j]),
        })
    columns = ["true", "predicted", "count", "share_of_true", "same_crop"]
    if not rows:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values(["count", "true"], ascending=[False, True], kind="stable") \
        .head(top).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Worst predictions
# ---------------------------------------------------------------------------
def worst_from_arrays(y_true, y_prob, k: int = 20) -> pd.DataFrame:
    """The k most confidently wrong samples, from labels and probabilities.

    Returns:
        DataFrame with ``index`` (position in the evaluated set), ``true``,
        ``predicted``, ``confidence`` (probability of the predicted class) and
        ``true_prob``, sorted by confidence, highest first. Fewer than k rows
        if the model makes fewer than k mistakes.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = y_prob.argmax(axis=1)
    wrong = np.flatnonzero(y_pred != y_true)
    confidence = y_prob[wrong, y_pred[wrong]]
    order = wrong[np.argsort(-confidence, kind="stable")][:k]
    return pd.DataFrame({
        "index": order.astype(int),
        "true": y_true[order],
        "predicted": y_pred[order],
        "confidence": y_prob[order, y_pred[order]],
        "true_prob": y_prob[order, y_true[order]],
    })


def worst_predictions(model, dataset, k: int = 20, class_names: list[str] | None = None) -> list[dict]:
    """Return the k most confidently wrong samples for error analysis.

    Runs ``model`` over a batched, UNSHUFFLED ``(image, label)`` dataset (the
    validation pipeline) with ``training=False`` and keeps the images of the
    k mistakes with the highest predicted-class probability. Only those k
    images are held in memory.

    Args:
        model: a Keras model returning class probabilities.
        dataset: batched tf.data.Dataset of (images, int labels).
        k: number of samples to return (at least 20 for the report).
        class_names: optional; adds ``true_name`` and ``predicted_name``.

    Returns:
        A list of at most k dicts, most confident mistake first, each with
        ``index``, ``true``, ``predicted``, ``confidence``, ``true_prob``,
        ``image`` (H x W x 3 float array in [0, 1]) and, with class names,
        ``true_name`` and ``predicted_name``.
    """
    kept: list[dict] = []
    offset = 0
    for images, labels in dataset:
        probs = np.asarray(model(images, training=False), dtype=np.float32)
        labels = np.asarray(labels).astype(int)
        preds = probs.argmax(axis=1)
        for i in np.flatnonzero(preds != labels):
            kept.append({
                "index": offset + int(i),
                "true": int(labels[i]),
                "predicted": int(preds[i]),
                "confidence": float(probs[i, preds[i]]),
                "true_prob": float(probs[i, labels[i]]),
                "image": np.asarray(images[i], dtype=np.float32),
            })
        kept.sort(key=lambda r: -r["confidence"])
        del kept[k:]
        offset += len(labels)
    if class_names is not None:
        for r in kept:
            r["true_name"] = class_names[r["true"]]
            r["predicted_name"] = class_names[r["predicted"]]
    return kept


def plot_image_grid(images, titles: list[str], path: str, cols: int = 5,
                    overlays=None, suptitle: str | None = None) -> str:
    """Save images in a grid with a small title each; optional heatmap overlays."""
    n = len(images)
    if n == 0:
        raise ValueError("no images to plot")
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    title_lines = max(str(t).count("\n") + 1 for t in titles)
    fig = Figure(figsize=(2.6 * cols, (2.5 + 0.16 * title_lines) * rows + (0.4 if suptitle else 0)),
                 layout="constrained")
    axes = np.atleast_1d(fig.subplots(rows, cols)).ravel()
    for ax in axes:
        ax.axis("off")
    for i in range(n):
        axes[i].imshow(np.clip(np.asarray(images[i]), 0, 1))
        if overlays is not None:
            h, w = np.asarray(images[i]).shape[:2]
            axes[i].imshow(overlays[i], cmap="jet", alpha=0.45, vmin=0, vmax=1,
                           extent=(-0.5, w - 0.5, h - 0.5, -0.5))
        axes[i].set_title(titles[i], fontsize=6.5)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def _outer_output(model, layer):
    """The tensor ``layer`` produces inside ``model``'s own graph, or None.

    For a nested model (ResNet-50 called inside Model C), ``layer.output`` is
    the output of its OWN graph; the call inside ``model`` is one of its
    inbound nodes. Try each until one is connected to ``model.inputs``.
    """
    import keras

    for node in getattr(layer, "_inbound_nodes", []):
        tensors = node.output_tensors
        if len(tensors) != 1 or len(tensors[0].shape) != 4:
            continue
        try:
            keras.Model(model.inputs, tensors[0])
        except ValueError:
            continue
        return tensors[0]
    return None


def gradcam_model(model, layer_name: str | None = None):
    """A Keras model mapping images to (feature maps of the target layer, probabilities).

    Args:
        model: a functional Keras model (e.g. a PrecisionModel) with one input.
        layer_name: a top-level layer of ``model`` with a 4-D output. Default:
            the LAST such layer, i.e. the final convolutional feature map
            (block 4 in Model A, the ResNet-50 backbone in Models B and C).

    Returns:
        ``(grad_model, layer_name)``.
    """
    import keras

    candidates = []
    for layer in model.layers:
        if layer_name is not None and layer.name != layer_name:
            continue
        tensor = _outer_output(model, layer)
        if tensor is not None:
            candidates.append((layer.name, tensor))
    if not candidates:
        what = f"layer {layer_name!r}" if layer_name else "any layer"
        raise ValueError(f"{what} of the model has no 4-D (feature map) output for Grad-CAM")
    name, tensor = candidates[-1]
    return keras.Model(model.inputs, [tensor, model.outputs[0]]), name


def grad_cam(model, images, class_indices=None, layer_name: str | None = None,
             grad_model=None) -> np.ndarray:
    """Grad-CAM heatmaps (Selvaraju et al. 2017), one per image, in [0, 1].

    For class c the heatmap is ReLU(sum_k alpha_k A_k), where A_k are the
    target layer's feature maps and alpha_k the spatial mean of
    d p_c / d A_k. It is upsampled to the image size (bilinear) and scaled
    so its maximum is 1 (an all-zero map stays zero).

    Args:
        model: the trained model (probabilities out); BatchNorm runs in
            inference mode (``training=False``).
        images: batch (N, H, W, 3) as the model takes it (values in [0, 1]).
        class_indices: class to explain per image; default = predicted class.
        layer_name: see ``gradcam_model``.
        grad_model: a model from ``gradcam_model`` to reuse across batches.

    Returns:
        float32 array (N, H, W).
    """
    import tensorflow as tf

    images = tf.convert_to_tensor(np.asarray(images, dtype=np.float32))
    if grad_model is None:
        grad_model, _ = gradcam_model(model, layer_name)
    with tf.GradientTape() as tape:
        features, probs = grad_model(images, training=False)
        features = tf.cast(features, tf.float32)
        probs = tf.cast(probs, tf.float32)
        if class_indices is None:
            classes = tf.argmax(probs, axis=1, output_type=tf.int32)
        else:
            classes = tf.convert_to_tensor(np.asarray(class_indices, dtype=np.int32))
        score = tf.gather(probs, classes, axis=1, batch_dims=1)
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[..., None]
    cam = tf.image.resize(cam, images.shape[1:3], method="bilinear")[..., 0].numpy()
    peak = cam.max(axis=(1, 2), keepdims=True)
    return np.where(peak > 0, cam / np.where(peak > 0, peak, 1.0), 0.0).astype(np.float32)


def leaf_mask(images, hue_range: tuple[float, float] = (0.04, 0.55),
              saturation_threshold: float = 0.15, value_threshold: float = 0.12) -> np.ndarray:
    """Approximate leaf pixels in PlantVillage photos: True = leaf, False = background.

    PlantVillage backdrops are grey with a pink, purple or blue tint, or
    black (many Corn images). Leaves and lesions are green, yellow or brown.
    So a pixel counts as leaf when its HSV hue is in the yellow-brown to green
    range ``hue_range`` (0 = red, 0.17 = yellow, 0.33 = green, 0.5 = cyan),
    it is saturated enough, and it is not near-black. Pink/purple/blue tints
    and black fall outside. This is an approximation, used only to measure
    where Grad-CAM attention goes; it was checked by eye on PlantVillage
    images of several crops.

    Args:
        images: (N, H, W, 3) or (H, W, 3) floats in [0, 1].

    Returns:
        Boolean array with the images' spatial shape, (N, H, W) or (H, W).
    """
    import tensorflow as tf

    images = np.asarray(images, dtype=np.float32)
    hsv = tf.image.rgb_to_hsv(np.clip(images, 0.0, 1.0)).numpy()
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((hue >= hue_range[0]) & (hue <= hue_range[1])
            & (sat > saturation_threshold) & (val > value_threshold))


def background_attention(cams, masks) -> pd.DataFrame:
    """How much Grad-CAM mass lies on the background, per image.

    Args:
        cams: (N, H, W) heatmaps from ``grad_cam``.
        masks: (N, H, W) booleans from ``leaf_mask`` (True = leaf).

    Returns:
        DataFrame with ``background_share`` (fraction of the heatmap's total
        mass on background pixels), ``background_area`` (fraction of the image
        that is background) and ``ratio`` = share / area. A ratio above 1
        means the model looks at the background MORE than a uniform heatmap
        would; well below 1 means it focuses on the leaf. Images whose
        heatmap is all zero, or that have no background, give NaN.
    """
    cams = np.asarray(cams, dtype=np.float64)
    background = ~np.asarray(masks, dtype=bool)
    total = cams.sum(axis=(1, 2))
    on_background = (cams * background).sum(axis=(1, 2))
    area = background.mean(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 0, on_background / total, np.nan)
        ratio = np.where(area > 0, share / area, np.nan)
    return pd.DataFrame({"background_share": share, "background_area": area, "ratio": ratio})
