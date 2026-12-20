"""Inference on raw input: an image file in, the top-3 classes out (#29).

Owner: Evaluation & Deployment Engineer.

A *model folder* is laid out like a run folder written by src/train.py:

    config.json         the run's merged config (model, image size, precision)
    val_metrics.json    its ``per_class`` keys give the class names in output order
    model.weights.h5    the trained weights (git-ignored; shared on Drive)

The default folder is ``models/final/``: copy the final run folder of #26
there (or point ``--model-dir`` / the ``FROSTLEAF_MODEL_DIR`` environment
variable at any run folder). In a fresh copy ``models/final/`` is empty, so the
seed-42 final run in ``experiments/runs/`` is used. Missing weights are
downloaded once, from ``FROSTLEAF_WEIGHTS_URL`` if it is set (Hugging Face
Spaces), else from the GitHub release listed in ``models/final/weights.json``.

Preprocessing is NOT reimplemented here: images are decoded with
``src.data.decode_image`` and resized/scaled with ``src.data.preprocess``,
the same functions the training and evaluation pipelines use. The model is
rebuilt with ``src.error_analysis.rebuild_model``, exactly as src/train.py
built it.

Usage:
    python -m src.predict path/to/leaf.jpg
    python -m src.predict leaf.jpg --model-dir experiments/runs/<run_id> --top-k 5
    python -m src.predict leaf.jpg --gradcam leaf_gradcam.png   # also save a Grad-CAM overlay
    python -m src.predict leaf.jpg --json
    python -m src.predict leaf.jpg --benchmark 50                # also time 50 predictions
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from src.config import PROJECT_ROOT

DEFAULT_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "final")
WEIGHTS_FILE = "model.weights.h5"
WEIGHTS_MANIFEST = os.path.join(DEFAULT_MODEL_DIR, "weights.json")


def _release_urls() -> dict[str, str]:
    """{final run ID: weights URL} from ``models/final/weights.json`` ({} if it is missing)."""
    if not os.path.isfile(WEIGHTS_MANIFEST):
        return {}
    with open(WEIGHTS_MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def resolve_model_dir(model_dir: str | None = None) -> str:
    """``model_dir``, else ``$FROSTLEAF_MODEL_DIR``, else ``models/final``.

    In a fresh copy of the repository ``models/final`` holds no run yet; then the
    first final run (seed 42) is used from ``experiments/runs/``.
    """
    chosen = model_dir or os.environ.get("FROSTLEAF_MODEL_DIR")
    if chosen:
        return chosen
    if not os.path.isfile(os.path.join(DEFAULT_MODEL_DIR, "config.json")):
        for run_id in _release_urls():
            run_dir = os.path.join(PROJECT_ROOT, "experiments", "runs", run_id)
            if os.path.isfile(os.path.join(run_dir, "config.json")):
                return run_dir
    return DEFAULT_MODEL_DIR


def _ensure_weights(model_dir: str) -> str:
    """Path of the weights file, downloaded first if it is missing.

    The address is ``$FROSTLEAF_WEIGHTS_URL`` or, for a final run folder, its
    entry in ``models/final/weights.json`` (the project's GitHub release).
    """
    path = os.path.join(model_dir, WEIGHTS_FILE)
    run_id = os.path.basename(os.path.normpath(model_dir))
    url = os.environ.get("FROSTLEAF_WEIGHTS_URL") or _release_urls().get(run_id)
    if not os.path.isfile(path) and url:
        import urllib.request

        os.makedirs(model_dir, exist_ok=True)
        print(f"downloading weights from {url} ...")
        urllib.request.urlretrieve(url, path)
    return path


class Predictor:
    """A loaded model plus its class names, ready to classify single images.

    Args:
        model_dir: model folder (see the module docstring).
        builder: model builder override (tests); default from ``model.name``.
        model, class_names, cfg: pass all three to skip loading (tests).
    """

    def __init__(self, model_dir: str | None = None, *, builder=None,
                 model=None, class_names: list[str] | None = None, cfg: dict | None = None):
        if model is not None:
            if class_names is None or cfg is None:
                raise ValueError("pass class_names and cfg together with model")
            self.model_dir = model_dir
            self.model, self.class_names, self.cfg = model, list(class_names), cfg
            self.model_size_mb = None
        else:
            from src.error_analysis import load_run_info, rebuild_model

            self.model_dir = resolve_model_dir(model_dir)
            if not os.path.isfile(os.path.join(self.model_dir, "config.json")):
                raise FileNotFoundError(
                    f"{self.model_dir} has no config.json. Copy the final run folder "
                    "(config.json, val_metrics.json, model.weights.h5) there, or pass --model-dir.")
            self.cfg, self.class_names = load_run_info(self.model_dir)
            weights = _ensure_weights(self.model_dir)
            self.model = rebuild_model(self.cfg, len(self.class_names), weights, builder)
            self.model_size_mb = os.path.getsize(weights) / 2**20
        self.image_size = int(self.cfg["data"]["image_size"])
        self._grad_model = None

    # ------------------------------------------------------------------ input
    def load_image(self, image) -> np.ndarray:
        """Return one preprocessed image, (size, size, 3) float32 in [0, 1].

        Args:
            image: a file path, encoded file bytes, or a uint8 (H, W, 3)
                array (e.g. from Gradio); RGBA and greyscale arrays are
                converted to RGB.
        """
        from src.data import decode_image, preprocess

        if isinstance(image, (str, os.PathLike)):
            with open(image, "rb") as f:
                image = f.read()
        if isinstance(image, (bytes, bytearray)):
            pixels = decode_image(bytes(image))
        else:
            pixels = np.asarray(image)
            if pixels.ndim == 2:
                pixels = np.stack([pixels] * 3, axis=-1)
            if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4):
                raise ValueError(f"expected an (H, W, 3) image, got shape {pixels.shape}")
            pixels = pixels[..., :3]
            if pixels.dtype != np.uint8:  # floats in [0, 1] -> uint8 like a decoded file
                pixels = np.clip(np.asarray(pixels, np.float32) * (255.0 if pixels.max() <= 1.0 else 1.0),
                                 0, 255).astype(np.uint8)
        return np.asarray(preprocess(pixels, self.image_size), dtype=np.float32)

    # ------------------------------------------------------------- prediction
    def probabilities(self, image) -> np.ndarray:
        """Class probabilities for one image, shape (K,)."""
        x = self.load_image(image)[None]
        return np.asarray(self.model(x, training=False), dtype=np.float32)[0]

    def predict(self, image, top_k: int = 3) -> dict:
        """Classify one image.

        Returns:
            ``{"top": [(class name, probability), ...] (top_k, most likely
            first), "inference_ms": model time for this image,
            "model_size_mb": size of the weights file (None if not loaded
            from disk)}``.
        """
        x = self.load_image(image)[None]
        start = time.perf_counter()
        probs = np.asarray(self.model(x, training=False), dtype=np.float32)[0]
        elapsed = (time.perf_counter() - start) * 1000.0
        order = np.argsort(-probs, kind="stable")[:max(1, int(top_k))]
        return {"top": [(self.class_names[i], float(probs[i])) for i in order],
                "inference_ms": round(elapsed, 1),
                "model_size_mb": None if self.model_size_mb is None else round(self.model_size_mb, 1)}

    def benchmark(self, image, runs: int = 30) -> dict:
        """Time one-image predictions; the first (warm-up) call is not counted.

        Returns:
            ``{"runs", "median_ms", "min_ms", "max_ms"}`` of the model time.
        """
        self.predict(image)
        times = [self.predict(image)["inference_ms"] for _ in range(max(1, int(runs)))]
        return {"runs": len(times), "median_ms": float(np.median(times)),
                "min_ms": min(times), "max_ms": max(times)}

    def gradcam(self, image, class_index: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Grad-CAM of one image (``src.evaluate.grad_cam``) for the predicted class.

        Returns:
            ``(preprocessed image (H, W, 3) in [0, 1], heatmap (H, W) in [0, 1])``.
        """
        from src.evaluate import grad_cam, gradcam_model

        x = self.load_image(image)[None]
        if self._grad_model is None:
            self._grad_model, _ = gradcam_model(self.model)
        classes = None if class_index is None else [int(class_index)]
        cam = grad_cam(self.model, x, classes, grad_model=self._grad_model)[0]
        return x[0], cam


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] heatmap (jet colours) onto a [0, 1] image; returns uint8 (H, W, 3)."""
    from matplotlib import colormaps

    heat = colormaps["jet"](np.clip(cam, 0, 1))[..., :3]
    mixed = (1 - alpha) * np.clip(image, 0, 1) + alpha * heat
    return (np.clip(mixed, 0, 1) * 255).round().astype(np.uint8)


_PREDICTOR: Predictor | None = None


def predict(image_path: str, top_k: int = 3, model_dir: str | None = None) -> list[tuple[str, float]]:
    """Top-k ``(class name, probability)`` for one image file (model loaded once)."""
    global _PREDICTOR
    if _PREDICTOR is None or (model_dir and _PREDICTOR.model_dir != model_dir):
        _PREDICTOR = Predictor(model_dir)
    return _PREDICTOR.predict(image_path, top_k=top_k)["top"]


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="leaf photo (JPEG/PNG/BMP/GIF)")
    parser.add_argument("--model-dir", default=None, help="model folder (default: models/final)")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--gradcam", default=None, help="also save a Grad-CAM overlay PNG here")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N",
                        help="also time N predictions of this image")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)

    predictor = Predictor(args.model_dir)
    result = predictor.predict(args.image, top_k=args.top_k)
    if args.gradcam:
        from PIL import Image

        image, cam = predictor.gradcam(args.image)
        os.makedirs(os.path.dirname(os.path.abspath(args.gradcam)), exist_ok=True)
        Image.fromarray(overlay(image, cam)).save(args.gradcam)
        result["gradcam"] = args.gradcam
    if args.benchmark:
        result["benchmark"] = predictor.benchmark(args.image, args.benchmark)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    from src.evaluate import short_name

    for rank, (name, prob) in enumerate(result["top"], 1):
        print(f"{rank}. {short_name(name):45s} {prob:7.2%}")
    size = f", model {result['model_size_mb']} MB" if result["model_size_mb"] is not None else ""
    print(f"inference {result['inference_ms']} ms{size}")
    if args.benchmark:
        b = result["benchmark"]
        print(f"benchmark: median {b['median_ms']:.1f} ms over {b['runs']} single-image calls "
              f"(min {b['min_ms']:.1f}, max {b['max_ms']:.1f})")
    if args.gradcam:
        print(f"Grad-CAM saved to {args.gradcam}")


if __name__ == "__main__":
    main()
