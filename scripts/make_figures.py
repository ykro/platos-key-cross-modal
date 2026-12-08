#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9.0", "numpy>=2.0.0"]
# ///
"""Generate two clean arXiv-style figures for Cross-Modal Plato's Key."""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)


def wilson_err(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return 100 * p, 100 * (p - lo), 100 * (hi - p)


def make_fig1() -> None:
    fig, (ax_diag, ax_bar) = plt.subplots(
        1, 2, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )

    # Panel (a): Clean protocol diagram
    ax_diag.set_xlim(0, 10)
    ax_diag.set_ylim(0, 10)
    ax_diag.axis("off")
    ax_diag.set_title("(a) Zero-shot cross-modal protocol", fontsize=10.5, fontweight="bold", loc="left", pad=8)

    def box(x, y, w, h, text, fc, ec="#333333", lw=1.0, fs=8.5, bold=False):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.18,rounding_size=0.25",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax_diag.add_patch(rect)
        ax_diag.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color="#111111"
        )

    # Calibration row (top)
    box(0.2, 7.6, 9.4, 1.8,
        "Step 1: Text-only calibration (825 facts, 0 entity overlap)\n"
        "Fit one orthogonal rotation R and scale s between Donor VLM and Blind LLM",
        fc="#F4F5F7", ec="#666666", lw=0.9, fs=8.2)

    # Test row (middle & bottom)
    box(0.2, 4.3, 2.5, 2.0,
        "Unseen Image\n(Egypt flag;\nno name in text)",
        fc="#EBF2FA", ec="#2B5B84", lw=1.1, fs=8.2, bold=True)
    box(3.3, 4.3, 2.9, 2.0,
        "Donor VLM\n(Qwen3.5 / Gemma 4)\nEarly visual_mean",
        fc="#EBF2FA", ec="#2B5B84", lw=1.1, fs=8.2)
    box(6.9, 4.3, 2.7, 2.0,
        "Apply R, s\n(text-calibrated)\n+ optional Shift",
        fc="#FFF5E6", ec="#C47D1A", lw=1.1, fs=8.2, bold=True)

    box(0.2, 0.9, 5.7, 2.1,
        "Frozen Text-Only LLM (Gemma 2 / Llama 3.1)\n"
        "Prompt: \"The capital of [Antarctica -> z_hat] is\"",
        fc="#EEF6EE", ec="#2E7D32", lw=1.1, fs=8.3)
    box(6.7, 0.9, 2.9, 2.1,
        "Output:\n\"Cairo\"\n(+13.83 log-prob)",
        fc="#E3F2E3", ec="#2E7D32", lw=1.3, fs=8.8, bold=True)

    kw = dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color="#333333", lw=1.2)
    ax_diag.annotate("", xy=(3.22, 5.3), xytext=(2.78, 5.3), arrowprops=kw)
    ax_diag.annotate("", xy=(6.82, 5.3), xytext=(6.28, 5.3), arrowprops=kw)
    ax_diag.annotate("", xy=(6.62, 1.95), xytext=(5.98, 1.95), arrowprops=kw)
    # Down arrow from Apply R to Frozen LLM
    ax_diag.annotate("", xy=(4.5, 3.08), xytext=(8.2, 4.22),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28",
                                     color="#C47D1A", lw=1.3, connectionstyle="arc3,rad=-0.18"))

    # Panel (b): Main bar chart with exact verified numbers
    pairs = [
        "Qwen3.5 (L8)\n-> Gemma 2",
        "Qwen3.5 (L8)\n-> Llama 3.1",
        "Gemma 4 (L4)\n-> Llama 3.1",
        "Gemma 4 (L4)\n-> Gemma 2",
    ]
    n = 59
    zs_k = [23, 18, 9, 7]
    sh_k = [25, 20, 9, 9]
    ctrl_k = [3, 1, 2, 3]

    zs_v, zs_lo, zs_hi = zip(*(wilson_err(k, n) for k in zs_k))
    sh_v, sh_lo, sh_hi = zip(*(wilson_err(k, n) for k in sh_k))
    ct_v, ct_lo, ct_hi = zip(*(wilson_err(k, n) for k in ctrl_k))

    x = np.arange(len(pairs))
    w = 0.26

    b1 = ax_bar.bar(x - w, zs_v, w, yerr=[zs_lo, zs_hi], capsize=3,
                    label="Zero-Shot R (text-only)", color="#2B5B84", error_kw={"lw": 0.9})
    b2 = ax_bar.bar(x, sh_v, w, yerr=[sh_lo, sh_hi], capsize=3,
                    label="R + Shift (59 val imgs)", color="#D9822B", error_kw={"lw": 0.9})
    b3 = ax_bar.bar(x + w, ct_v, w, yerr=[ct_lo, ct_hi], capsize=3,
                    label="Shuffled 16x16 control", color="#9AA0A6", error_kw={"lw": 0.9})

    ax_bar.axhline(2.0, color="#666666", linestyle="--", linewidth=0.9, label="Chance (2.0%)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(pairs, fontsize=8.5)
    ax_bar.set_ylabel("Top-1@50 Accuracy (%)", fontsize=9.5)
    ax_bar.set_ylim(0, 66)
    ax_bar.set_title("(b) Blind-LLM accuracy on 59 unseen images (95% Wilson CI)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_bar.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax_bar.grid(axis="y", linestyle=":", alpha=0.4)

    for bars, highs in ((b1, zs_hi), (b2, sh_hi)):
        for bar, hi in zip(bars, highs):
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + hi + 1.2, f"{h:.1f}%",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fig1_cross_modal_overview.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    g2 = json.loads((RES / "results_gemma2_9b.json").read_text())
    l3 = json.loads((RES / "results_llama31_8b.json").read_text())
    g2_r = json.loads((RES / "reinforce_gemma2_9b.json").read_text())
    l3_r = json.loads((RES / "reinforce_llama31_8b.json").read_text())

    layers = [3, 6, 8, 10, 13, 18]
    depths = [100 * l / 32.0 for l in layers]

    g2_vm = [
        100 * g2_r["donors"]["qwen35_9b"]["early_layers"][f"L{l}"]["real_visual_mean"]["top1"]
        if f"L{l}" in g2_r["donors"]["qwen35_9b"]["early_layers"]
        else 100 * g2["donors"]["qwen35_9b"]["exp3_layer_sweep"][f"L{l}_visual_mean"]["top1"]
        for l in layers
    ]
    g2_pl = [100 * g2["donors"]["qwen35_9b"]["exp3_layer_sweep"][f"L{l}_prompt_last"]["top1"] for l in layers]
    l3_vm = [
        100 * l3_r["donors"]["qwen35_9b"]["early_layers"][f"L{l}"]["real_visual_mean"]["top1"]
        if f"L{l}" in l3_r["donors"]["qwen35_9b"]["early_layers"]
        else 100 * l3["donors"]["qwen35_9b"]["exp3_layer_sweep"][f"L{l}_visual_mean"]["top1"]
        for l in layers
    ]
    l3_pl = [100 * l3["donors"]["qwen35_9b"]["exp3_layer_sweep"][f"L{l}_prompt_last"]["top1"] for l in layers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel (a): Depth sweep visual_mean vs prompt_last
    ax1.plot(depths, g2_vm, marker="o", lw=2.0, color="#2B5B84", label="Gemma 2 (visual_mean)")
    ax1.plot(depths, l3_vm, marker="s", lw=2.0, color="#2E7D32", label="Llama 3.1 (visual_mean)")
    ax1.plot(depths, g2_pl, marker="o", lw=1.3, ls="--", color="#8A99A8", label="Gemma 2 (prompt_last)")
    ax1.plot(depths, l3_pl, marker="s", lw=1.3, ls="--", color="#A5B8A6", label="Llama 3.1 (prompt_last)")
    ax1.axhline(2.0, color="#666666", ls=":", lw=0.9)
    ax1.axvspan(18, 27, color="#EBF2FA", alpha=0.5, zorder=0)
    ax1.text(22.5, 42.5, "Early peak\n(L6-L8)", ha="center", va="top", fontsize=8.0, color="#2B5B84", fontweight="bold")
    ax1.set_xlabel("Donor Qwen3.5-9B Depth (% of 32 layers)", fontsize=9.5)
    ax1.set_ylabel("Zero-Shot Top-1@50 (%)", fontsize=9.5)
    ax1.set_ylim(0, 46)
    ax1.set_xticks(depths)
    ax1.set_xticklabels([f"L{l}\n({int(round(d))}%)" for l, d in zip(layers, depths)], fontsize=8.0)
    ax1.set_title("(a) Exploratory donor depth sweep (text-only R)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel (b): Centroid shift gain at L3 vs L6 vs L8 (Qwen3.5 -> Gemma 2)
    early_labels = ["L3 (9%)", "L6 (19%)", "L8 (25%)"]
    zs_early = [8.5, 27.1, 39.0]
    sh_early = [32.2, 42.4, 42.4]
    x2 = np.arange(len(early_labels))
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, zs_early, w2, color="#2B5B84", label="Zero-Shot R (text-only)")
    ax2.bar(x2 + w2 / 2, sh_early, w2, color="#D9822B", label="R + Shift (59 val imgs)")
    ax2.annotate("+23.7 pts\n(p = 0.0013)", xy=(0 + w2 / 2, 32.5), xytext=(0.42, 40.5),
                 ha="center", fontsize=8.0, fontweight="bold", color="#B35C00",
                 arrowprops=dict(arrowstyle="->", color="#B35C00", lw=1.0))
    ax2.text(2 + w2 / 2, 43.8, "+3.4 pts (ns)", ha="center", fontsize=7.8, color="#555555")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(early_labels, fontsize=8.5)
    ax2.set_ylabel("Top-1@50 Accuracy (%)", fontsize=9.5)
    ax2.set_ylim(0, 56)
    ax2.set_title("(b) Centroid shift effect (Qwen3.5 -> Gemma 2)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fig2_depth_and_centroid.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Saved figures to", OUT)
