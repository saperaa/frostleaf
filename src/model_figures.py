"""Architecture drawings and per-layer tables of Models A, B and C (rubric 3.1 and 3.2).

Owner: Model Architect.

Every parameter count in the tables is computed from the layer's shape with the
hand formulas of report/model_a_design.md, NOT read from Keras:

* Conv2D: k x k x C_in x C_out + C_out
* BatchNorm: 4 x C (gamma and beta can train; the moving mean and variance cannot)
* Dense: n_in x n_out + n_out

The script then checks every layer and every total against Keras and stops if one differs.

Usage (no weights or data needed, about 10 s on a CPU):
    python -m src.model_figures      # -> report/model_layers.md, report/figures/model_architectures.png
"""

from __future__ import annotations

import os

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.config import PROJECT_ROOT, load_config

NUM_CLASSES = 38
OUT_MD = os.path.join(PROJECT_ROOT, "report", "model_layers.md")
OUT_PNG = os.path.join(PROJECT_ROOT, "report", "figures", "model_architectures.png")

TRAINED, FINAL_ONLY, FROZEN, PLAIN = "#CFE8D8", "#FBE3C0", "#D9DEE3", "#FFFFFF"


def build_models(num_classes: int = NUM_CLASSES) -> dict:
    """Build Models A, B, C and the final C (conv4 + conv5) without downloading weights."""
    from src.models import build_model_a_scratch, build_model_b_frozen, build_model_c_finetune

    def cfg(name, **model):
        c = load_config(name)
        c["model"].update(weights=None, init_from=None, **model)
        return c

    return {
        "A": build_model_a_scratch(cfg("model_a.yaml"), num_classes),
        "B": build_model_b_frozen(cfg("model_b.yaml"), num_classes),
        "C": build_model_c_finetune(cfg("base.yaml"), num_classes),
        "C final": build_model_c_finetune(cfg("final.yaml"), num_classes),
    }


def _shape(tensor) -> tuple:
    """Output shape without the batch axis."""
    return tuple(int(d) for d in tensor.shape[1:])


def hand_count(layer) -> tuple[int, str]:
    """Parameters of one layer from its shape, with the arithmetic as text."""
    kind = type(layer).__name__
    if kind == "Conv2D":
        k1, k2 = layer.kernel_size
        c_in, c_out = int(layer.input.shape[-1]), int(layer.filters)
        bias = c_out if layer.use_bias else 0
        return k1 * k2 * c_in * c_out + bias, f"{k1}·{k2}·{c_in}·{c_out} + {bias}"
    if kind == "BatchNormalization":
        c = int(layer.output.shape[-1])
        return 4 * c, f"4·{c}"
    if kind == "Dense":
        n_in, n_out = int(layer.input.shape[-1]), int(layer.units)
        return n_in * n_out + n_out, f"{n_in}·{n_out} + {n_out}"
    return 0, "–"


def flat_layers(model) -> list:
    """All layers in order, with the nested ResNet-50 opened up."""
    out = []
    for layer in model.layers:
        out.extend(layer.layers if hasattr(layer, "layers") else [layer])
    return out


def layer_rows(model) -> list[dict]:
    """One row per layer; raises if a hand count differs from Keras."""
    rows = []
    for layer in flat_layers(model):
        params, text = hand_count(layer)
        if params != layer.count_params():
            raise AssertionError(f"{layer.name}: hand count {params} != Keras {layer.count_params()}")
        # A trainable BatchNorm trains gamma and beta only: half of its 4·C parameters.
        trains = 0 if not layer.trainable else params // 2 if "BatchNorm" in type(layer).__name__ else params
        if trains != sum(int(np.prod(w.shape)) for w in layer.trainable_weights):
            raise AssertionError(f"{layer.name}: trainable hand count {trains} differs from Keras")
        rows.append({"name": layer.name, "type": type(layer).__name__, "shape": _shape(layer.output),
                     "text": text, "params": params, "trains": trains})
    if sum(r["params"] for r in rows) != model.count_params():
        raise AssertionError(f"{model.name}: the layers do not add up to model.count_params()")
    return rows


def _fmt_shape(shape) -> str:
    """(80, 80, 32) -> ``80 × 80 × 32``."""
    return " × ".join(str(d) for d in shape)


def _table(rows: list[dict], trains: dict[str, set] | None = None) -> list[str]:
    """Markdown lines of one layer table; ``trains`` adds one yes/no column per model."""
    trains = trains or {}
    lines = ["| # | Layer | Type | Output shape | Hand count | Params |" + "".join(f" {m} |" for m in trains),
             "|---:|---|---|---|---|---:|" + "---|" * len(trains)]
    for i, r in enumerate(rows):
        marks = "".join(f" {('trains' if r['name'] in names else 'frozen') if r['params'] else '–'} |"
                        for names in trains.values())
        lines.append(f"| {i} | `{r['name']}` | {r['type']} | {_fmt_shape(r['shape'])} | {r['text']} "
                     f"| {r['params']:,} |{marks}")
    return lines


def layers_markdown(models: dict) -> str:
    """The whole report/model_layers.md text."""
    rows = {k: layer_rows(m) for k, m in models.items()}
    trains = {k: {r["name"] for r in rows[k] if r["trains"]} for k in ("B", "C", "C final")}
    total = {k: sum(r["params"] for r in v) for k, v in rows.items()}
    train = {k: sum(r["trains"] for r in v) for k, v in rows.items()}
    lines = [
        "# Every layer of Models A, B and C: output shape and parameter count", "",
        "Built by `python -m src.model_figures`. The counts come from the hand formulas "
        "(Conv2D k·k·C_in·C_out + C_out, BatchNorm 4·C, Dense n_in·n_out + n_out); the script checks each "
        "one against Keras and stops on a mismatch. Why each choice was made: `report/model_a_design.md`, "
        "`report/model_b_c_design.md`.", "",
        "![Architectures](figures/model_architectures.png)", "",
        "| Model | Total (hand) | Trainable (hand) | Non-trainable | Matches `model.summary()` |",
        "|---|---:|---:|---:|---|",
    ]
    labels = {"A": "A: CNN from scratch", "B": "B: ResNet-50 frozen", "C": "C: conv5 fine-tuned",
              "C final": "Final C: conv4 + conv5 fine-tuned"}
    for k, label in labels.items():
        lines.append(f"| {label} | {total[k]:,} | {train[k]:,} | {total[k] - train[k]:,} | yes |")
    lines += ["", f"## Model A ({len(rows['A'])} layers)", "", *_table(rows["A"]), "",
              f"## Models B and C ({len(rows['C'])} layers, ResNet-50 opened up)", "",
              "B and C have the same layers and shapes; only what trains differs. BatchNorm stays frozen "
              "in all of them.", "",
              *_table(rows["C"], {"B": trains["B"], "C": trains["C"], "Final C": trains["C final"]}), ""]
    return "\n".join(lines)


def _draw_row(ax, y: float, title: str, boxes: list[tuple]) -> None:
    """Draw one model as a left-to-right chain of (name, detail, shape, params, colour)."""
    ax.text(0, y + 0.86, title, fontsize=10, fontweight="bold", va="bottom")
    n, gap = len(boxes), 0.16
    width = (10 - gap * (n - 1)) / n
    for i, (name, detail, shape, params, colour) in enumerate(boxes):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, y), width, 0.76, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=colour, edgecolor="#33414D", linewidth=0.9))
        mid = x + width / 2
        ax.text(mid, y + 0.64, name, ha="center", va="center", fontsize=8.2, fontweight="bold")
        ax.text(mid, y + 0.43, detail, ha="center", va="center", fontsize=6.8, linespacing=1.15)
        ax.text(mid, y + 0.20, shape, ha="center", va="center", fontsize=7.4, color="#1F4E79")
        ax.text(mid, y + 0.07, params, ha="center", va="center", fontsize=6.8, color="#444444")
        if i:
            ax.add_patch(FancyArrowPatch((x - gap, y + 0.38), (x, y + 0.38), arrowstyle="-|>",
                                         mutation_scale=7, color="#33414D", linewidth=0.9, shrinkA=0, shrinkB=0))


def draw_architectures(models: dict, path: str = OUT_PNG) -> str:
    """Save the three architectures, with shapes and counts read from the checked layer rows."""
    def stage(rows, prefix):
        """(output shape, parameters) of all layers whose name starts with ``prefix``."""
        part = [r for r in rows if r["name"].startswith(prefix)]
        return _fmt_shape(part[-1]["shape"]).replace(" ", ""), f"{sum(r['params'] for r in part):,}"

    a, c = layer_rows(models["A"]), layer_rows(models["C"])
    row_a = [("Input", "RGB in [0, 1]", "160×160×3", "0", PLAIN)]
    for i, f in enumerate((32, 64, 128, 256), 1):
        row_a.append((f"Block {i}", f"Conv 3×3, {f} + BN\nReLU + MaxPool 2×2", *stage(a, f"block{i}_"), TRAINED))
    row_a += [("GAP", "+ Dropout 0.3", "256", "0", PLAIN),
              ("Dense", "softmax", "38", stage(a, "classifier")[1], TRAINED)]

    details = {"conv1": "7×7/2, 64\n+ MaxPool 3×3/2", "conv2": "3 bottleneck\nblocks",
               "conv3": "4 bottleneck\nblocks", "conv4": "6 bottleneck\nblocks", "conv5": "3 bottleneck\nblocks"}

    def resnet(colours):
        """The shared B/C chain with one colour per stage."""
        row = [("Input", "×255, BGR,\n− ImageNet mean", "160×160×3", "0", PLAIN)]
        for s, d in details.items():
            shape, params = stage(c, s + "_")
            if s == "conv1":  # the stage ends with pool1_pool
                shape = stage(c, "pool1_pool")[0]
            row.append((s, d, shape, params, colours[s]))
        return row + [("GAP", "+ Dropout 0.3", "2048", "0", PLAIN),
                      ("Dense", "softmax", "38", stage(c, "classifier")[1], TRAINED)]

    frozen = dict.fromkeys(details, FROZEN)
    fig = Figure(figsize=(11, 4.9))
    ax = fig.add_axes((0.01, 0.06, 0.98, 0.93))
    _draw_row(ax, 2.5, "Model A: CNN from scratch (400,102 parameters)", row_a)
    _draw_row(ax, 1.25, "Model B: ImageNet ResNet-50, frozen, new head (23,665,574 parameters, 77,862 train)",
              resnet(frozen))
    _draw_row(ax, 0.0, "Model C: the same network, fine-tuned (15,031,334 train; final model 22,119,462)",
              resnet({**frozen, "conv4": FINAL_ONLY, "conv5": TRAINED}))
    for x, colour, text in ((0, TRAINED, "trains"), (0.95, FINAL_ONLY, "trains in the final model only"),
                            (3.3, FROZEN, "frozen (ImageNet weights)"), (5.35, PLAIN, "no parameters")):
        ax.add_patch(FancyBboxPatch((x, -0.3), 0.22, 0.13, boxstyle="square,pad=0", facecolor=colour,
                                    edgecolor="#33414D", linewidth=0.8))
        ax.text(x + 0.3, -0.235, text, va="center", fontsize=8)
    ax.text(10, -0.235, "blue = output shape, grey = parameters", va="center", ha="right", fontsize=8)
    ax.set_xlim(-0.03, 10.03)
    ax.set_ylim(-0.36, 3.6)
    ax.axis("off")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    return path


def main() -> None:
    """Write the layer tables and the drawing."""
    models = build_models()
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(layers_markdown(models))
    print("saved", OUT_MD)
    print("saved", draw_architectures(models))


if __name__ == "__main__":
    main()
