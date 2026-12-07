"""Plots: training curves, ablation comparison, attention heatmaps."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

PLOTS = Path(__file__).parent / "plots"
BLUE, GREY, ORANGE = "#2563eb", "#9ca3af", "#ea580c"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def loss_curves(results):
    h = results["main"]["history"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([r["step"] for r in h], [r["train_loss"] for r in h], color=GREY, label="train")
    ax.plot([r["step"] for r in h], [r["val_loss"] for r in h], color=BLUE, lw=2, label="validation")
    for name, color in (("uniform", "#d1d5db"), ("unigram", "#d1d5db"), ("bigram", ORANGE)):
        if name in results.get("baselines", {}):
            v = results["baselines"][name]["val_loss"]
            ax.axhline(v, ls="--", lw=1, color=color)
            ax.text(h[-1]["step"], v + 0.03, f"{name} baseline {v:.2f}", ha="right", fontsize=8, color="#555")
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy (nats per character)")
    ax.set_title(f"Mini GPT ({results['main']['params'] / 1e6:.2f}M params) on Tiny Shakespeare")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "loss_curves.png", dpi=150)
    plt.close(fig)


def ablations(results):
    ab = results["ablations"]
    labels = {"full": "Full model", "no_positional_embedding": "No positional embedding",
              "no_residual_connections": "No residual connections", "single_head": "1 attention head (not 4)",
              "context_8_chars": "Context of 8 chars (not 64)"}
    names = sorted(ab, key=lambda n: ab[n]["val_loss"])
    vals = [ab[n]["val_loss"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [BLUE if n == "full" else GREY for n in names]
    bars = ax.barh([labels[n] for n in names], vals, color=colors)
    if "baselines" in results:
        b = results["baselines"]["bigram"]["val_loss"]
        ax.axvline(b, ls="--", color=ORANGE, lw=1)
        ax.text(b, len(names) - 0.4, f" bigram {b:.2f}", color=ORANGE, fontsize=8, va="bottom")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(min(vals) - 0.15, max(max(vals), results.get("baselines", {}).get("bigram", {}).get("val_loss", 0)) + 0.15)
    ax.set_xlabel("validation loss (lower is better)")
    ax.set_title("Ablations: same budget, one component changed")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "ablations.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def attention_heatmaps(model, tok, text="ROMEO:\nWhat light through yonder window breaks?"):
    device = next(model.parameters()).device
    idx = torch.tensor([tok.encode(text)], device=device)
    model.eval()
    model(idx, return_attn=True)
    maps = model.attention_maps()
    layers = [0, len(maps) - 1]
    n_head = maps[0].shape[1]
    fig, axes = plt.subplots(len(layers), n_head, figsize=(3.2 * n_head, 3.4 * len(layers)))
    chars = [c if c != "\n" else "⏎" for c in text]
    for r, layer in enumerate(layers):
        for h in range(n_head):
            ax = axes[r, h]
            ax.imshow(maps[layer][0, h].cpu(), cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"layer {layer + 1}, head {h + 1}", fontsize=9)
            ax.set_xticks(range(len(chars)))
            ax.set_xticklabels(chars, fontsize=4)
            ax.set_yticks(range(len(chars)))
            ax.set_yticklabels(chars, fontsize=4)
    fig.suptitle("Attention weights: row = character being predicted from, column = character attended to.\n"
                 "Upper triangle is empty: the causal mask stops the model looking ahead.", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS / "attention_heads.png", dpi=170)
    plt.close(fig)
    model.train()


def make_all_plots(results, model, tok):
    PLOTS.mkdir(exist_ok=True)
    loss_curves(results)
    if "ablations" in results:
        ablations(results)
    attention_heatmaps(model, tok)
