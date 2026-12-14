"""FrostLeaf Gradio demo (#29): upload a leaf photo, get the top-3 diseases and a Grad-CAM.

Owner: Evaluation & Deployment Engineer.

All the work is done by ``src.predict.Predictor`` (same preprocessing and
model as training); this file only builds the interface.

Run locally or on Colab from the repository root:
    python -m app.app                              # model from models/final/
    python -m app.app --model-dir experiments/runs/<run_id> --share   # public link (Colab)

On Hugging Face Spaces, set FROSTLEAF_MODEL_DIR (folder with config.json and
val_metrics.json) and FROSTLEAF_WEIGHTS_URL (direct link to model.weights.h5).
"""

from __future__ import annotations

import argparse
import os
import sys

if __package__ in (None, ""):  # `python app/app.py` (Spaces): make `src` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluate import short_name  # noqa: E402
from src.predict import Predictor, overlay  # noqa: E402

TITLE = "FrostLeaf: plant disease from a leaf photo"
DESCRIPTION = (
    "Upload a photo of **one leaf**. The model (ResNet-50 fine-tuned on PlantVillage, 38 crop/disease "
    "classes) returns its 3 most likely classes and a Grad-CAM heatmap of where it looked. It was trained "
    "on lab photos of single leaves on a plain background; field photos with many leaves or busy "
    "backgrounds are harder (see the PlantDoc results in the report). Not a substitute for an agronomist."
)


def classify(predictor: Predictor, image, top_k: int = 3):
    """Gradio callback: ``(label dict, Grad-CAM overlay, info markdown)`` for one image."""
    if image is None:
        return {}, None, "Upload a leaf photo first."
    result = predictor.predict(image, top_k=top_k)
    labels = {short_name(name): prob for name, prob in result["top"]}
    best = predictor.class_names.index(result["top"][0][0])
    pixels, cam = predictor.gradcam(image, class_index=best)
    size = f" · model {result['model_size_mb']} MB" if result["model_size_mb"] is not None else ""
    info = (f"Grad-CAM of **{short_name(result['top'][0][0])}** (red = most important). "
            f"Inference {result['inference_ms']} ms{size}.")
    return labels, overlay(pixels, cam), info


def build_demo(predictor: Predictor, examples: list[str] | None = None):
    """Return the ``gr.Blocks`` app for a loaded predictor."""
    import gradio as gr

    with gr.Blocks(title="FrostLeaf") as demo:
        gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="numpy", label="Leaf photo", sources=["upload", "webcam", "clipboard"])
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                labels = gr.Label(num_top_classes=3, label="Top-3 prediction")
                heatmap = gr.Image(type="numpy", label="Grad-CAM", interactive=False)
                info = gr.Markdown()
        outputs = [labels, heatmap, info]
        button.click(lambda img: classify(predictor, img), inputs=image, outputs=outputs)
        image.upload(lambda img: classify(predictor, img), inputs=image, outputs=outputs)
        if examples:
            gr.Examples(examples=examples, inputs=image)
    return demo


def _example_images(folder: str, limit: int = 6) -> list[str]:
    """Up to ``limit`` image files in ``folder`` (for the examples row)."""
    if not folder or not os.path.isdir(folder):
        return []
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return [os.path.join(folder, f) for f in files[:limit]]


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=None, help="model folder (default: models/final)")
    parser.add_argument("--examples", default=None, help="folder of example leaf photos")
    parser.add_argument("--share", action="store_true", help="public gradio.live link (Colab)")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    predictor = Predictor(args.model_dir)
    print(f"model: {predictor.model_dir} ({len(predictor.class_names)} classes)")
    demo = build_demo(predictor, _example_images(args.examples))
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
