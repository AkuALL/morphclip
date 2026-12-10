"""Generate clean, editorial, publication-grade figures for MorphCLIP (CIRR + 50K Scaling)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Editorial Graphite + Cobalt palette (matches MorphCLIP UI)
INK = "#171717"
INK_2 = "#525252"
MUTED = "#737373"
GRID = "#E5E7EB"
COBALT = "#1D4ED8"
SLATE = "#64748B"
SILVER = "#CBD5E1"
AMBER = "#B45309"

METHOD_SHORT = {
    "E1: Auto Edited Caption": "Auto\nCaption",
    "E2: Linear Composed": "Linear\nComposition",
    "E2b: Delta Composed": "Delta-Text\nComposition",
    "E3: Static RRF (E1+E2b)": "Equal-Weight\nRRF",
    "E4: Adaptive RRF (E1+E2b)": "Adaptive\nRRF",
}

METHOD_LEGEND = {
    "E1: Auto Edited Caption": "Auto Edited Caption (Path A)",
    "E2: Linear Composed": "Linear Composition (Baseline)",
    "E2b: Delta Composed": "Delta-Text Composition (Path B)",
    "E3: Static RRF (E1+E2b)": "Equal-Weight Dual-Path RRF",
    "E4: Adaptive RRF (E1+E2b)": "Adaptive Dual-Path RRF",
}


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D4D4D8")
    ax.spines["bottom"].set_color("#D4D4D8")
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color=GRID, alpha=0.9)
    ax.set_axisbelow(True)


def plot_cirr_val_comparison(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Clean two-panel bar chart: CIRR Val (2.3K) Global Recall@K (±95% CI) + Fine-Grained R_subset@K."""
    val_df = metrics_df[metrics_df["Scale"].str.contains("2.3K")].copy()
    methods = val_df["Method"].tolist()
    short_labels = [METHOD_SHORT.get(m, m) for m in methods]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.patch.set_facecolor("white")

    x = np.arange(len(methods))
    w = 0.25

    # Left: Global Recall@1, @5, @10
    for offset, (col, ci_col, label, color) in enumerate(
        [
            ("R@1", "R@1_ci95", "Recall@1", COBALT),
            ("R@5", "R@5_ci95", "Recall@5", SLATE),
            ("R@10", "R@10_ci95", "Recall@10", SILVER),
        ]
    ):
        vals = val_df[col].to_numpy(dtype=float)
        errs = val_df[ci_col].to_numpy(dtype=float) if ci_col in val_df.columns else np.zeros_like(vals)
        bars = ax1.bar(
            x + (offset - 1) * w,
            vals,
            width=w,
            yerr=errs,
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#404040", "capthick": 1.0},
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, v, e in zip(bars, vals, errs):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + e + 1.8,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if col == "R@1" else "normal",
                color=INK if col == "R@1" else INK_2,
            )

    _style_axes(ax1)
    ax1.set_title("CIRR Validation (2.3K Gallery) — Global Recall@K (±95% CI)", fontsize=12, fontweight="bold", color=INK, pad=14, loc="left")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.5, color=INK)
    ax1.set_ylabel("Recall (%)", fontsize=10.5, color=INK_2)
    ax1.set_ylim(0, 88)
    ax1.legend(frameon=False, ncol=3, loc="upper right", fontsize=9.5)

    # Right: Fine-Grained R_subset@1, @2, @3
    for offset, (col, label, color) in enumerate(
        [
            ("R_sub@1", "R_subset@1", COBALT),
            ("R_sub@2", "R_subset@2", SLATE),
            ("R_sub@3", "R_subset@3", SILVER),
        ]
    ):
        if col not in val_df.columns:
            continue
        vals = val_df[col].to_numpy(dtype=float)
        bars = ax2.bar(
            x + (offset - 1) * w,
            vals,
            width=w,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.5,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if col == "R_sub@1" else "normal",
                color=INK if col == "R_sub@1" else INK_2,
            )

    _style_axes(ax2)
    ax2.set_title("Fine-Grained 6-Image Subset Recall (R_subset@K)", fontsize=12, fontweight="bold", color=INK, pad=14, loc="left")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.5, color=INK)
    ax2.set_ylabel("Subset Recall (%)", fontsize=10.5, color=INK_2)
    ax2.set_ylim(0, 106)
    ax2.legend(frameon=False, ncol=3, loc="upper right", fontsize=9.5)

    plt.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_scaling_and_faiss(metrics_df: pd.DataFrame, latency_df: pd.DataFrame, out_path: Path) -> None:
    """Clean two-panel scaling figure: R@1 Scale-Dependent Crossover (2.3K->50K) + FAISS Latency."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("white")

    scale_order = ["CIRR Val (2.3K)", "CIRR Full (21.5K)", "CIRR + COCO (50K)"]
    scale_labels = ["2.3K\n(CIRR Val)", "21.5K\n(CIRR Full)", "50K\n(CIRR + COCO)"]
    x_pos = np.arange(len(scale_order))

    # Show 4 clean, distinct curves (highlight Adaptive RRF in Cobalt & Auto Caption in Ink)
    curve_specs = [
        ("E4: Adaptive RRF (E1+E2b)", COBALT, "-", 2.8, 7.5, 5, "Adaptive Dual-Path RRF (9.0%)"),
        ("E3: Static RRF (E1+E2b)", "#60A5FA", "--", 1.8, 6.0, 4, "Equal-Weight RRF (8.5%)"),
        ("E1: Auto Edited Caption", INK, "--", 2.0, 6.5, 4, "Auto Edited Caption (7.5%)"),
        ("E2b: Delta Composed", AMBER, ":", 1.8, 5.5, 3, "Delta-Text Composition (7.5%)"),
        ("E2: Linear Composed", "#A1A1AA", ":", 1.6, 5.0, 2, "Linear Composition (5.5%)"),
    ]

    # Carefully spaced right-edge label y-positions at x=2 so ZERO labels ever collide
    right_y_offsets = {
        "E4: Adaptive RRF (E1+E2b)": 10.6,
        "E3: Static RRF (E1+E2b)": 8.8,
        "E1: Auto Edited Caption": 7.1,
        "E2b: Delta Composed": 5.5,
        "E2: Linear Composed": 3.8,
    }

    for method, color, ls, lw, ms, zord, end_label in curve_specs:
        sub = metrics_df[metrics_df["Method"] == method].set_index("Scale").reindex(scale_order)
        y = sub["R@1"].to_numpy(dtype=float)
        ax1.plot(
            x_pos,
            y,
            marker="o",
            linestyle=ls,
            linewidth=lw,
            markersize=ms,
            color=color,
            zorder=zord,
        )
        # Direct end-of-line label on the right (clean editorial style, zero overlap)
        target_y = right_y_offsets[method]
        ax1.plot([2.03, 2.11], [y[-1], target_y], color=color, linewidth=0.9, alpha=0.6)
        ax1.text(
            2.13,
            target_y,
            end_label,
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if "Adaptive" in method else "normal",
            color=color if "Adaptive" in method or method.startswith("E1") else INK_2,
        )

    # Annotate key points at 2.3K cleanly (only top & bottom + Adaptive to avoid clutter)
    ax1.annotate("22.0%", (0, 22.0), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK, fontweight="bold")
    ax1.annotate("19.5%", (0, 19.5), xytext=(-2, -16), textcoords="offset points", ha="center", fontsize=9, color=COBALT, fontweight="bold")
    ax1.annotate("11.5%", (0, 11.5), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, color=MUTED)

    # Subtle highlight box around 50K crossover
    ax1.axvspan(1.86, 2.08, color="#EFF6FF", alpha=0.85, zorder=0)
    ax1.text(
        1.97,
        22.8,
        "50K Crossover:\nAdaptive RRF leads",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color=COBALT,
    )

    _style_axes(ax1)
    ax1.set_title("Scale-Dependent Fusion Crossover — Recall@1 Across 2.3K → 50K", fontsize=12, fontweight="bold", color=INK, pad=14, loc="left")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(scale_labels, fontsize=9.8, color=INK)
    ax1.set_xlim(-0.22, 3.22)
    ax1.set_ylim(2.5, 25.0)
    ax1.set_ylabel("Recall@1 (%)", fontsize=10.5, color=INK_2)

    # Right: FAISS vs NumPy latency with generous headroom (no title overlap!)
    lat = latency_df.set_index("Scale").reindex(scale_order).reset_index()
    w = 0.34
    ax2.bar(x_pos - w / 2, lat["NumPy Top-50 (ms)"], width=w, label="NumPy BLAS", color=SILVER, edgecolor="white")
    if lat["FAISS Top-50 (ms)"].notna().all():
        ax2.bar(x_pos + w / 2, lat["FAISS Top-50 (ms)"], width=w, label="FAISS IndexFlatIP", color=COBALT, edgecolor="white")
        for xi, (np_v, fa_v, sp) in enumerate(
            zip(lat["NumPy Top-50 (ms)"], lat["FAISS Top-50 (ms)"], lat["Speedup (x)"])
        ):
            ax2.text(xi - w / 2, np_v + 0.12, f"{np_v:.2f} ms", ha="center", va="bottom", fontsize=8.8, color=INK_2)
            ax2.text(
                xi + w / 2,
                fa_v + 0.12,
                f"{fa_v:.2f} ms\n({sp:.2f}×)",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color=COBALT,
            )

    _style_axes(ax2)
    ax2.set_title("Top-50 Vector Search Latency (Exact Scan)", fontsize=12, fontweight="bold", color=INK, pad=14, loc="left")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(scale_labels, fontsize=9.8, color=INK)
    ax2.set_ylabel("Avg. Latency per Query (ms)", fontsize=10.5, color=INK_2)
    ax2.set_ylim(0, 5.45)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.5)

    plt.tight_layout(w_pad=3.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_linkedin_50k_card(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Mobile-friendly 50K results summary card (R@1 & MRR horizontal bars) designed for LinkedIn."""
    sub50 = metrics_df[metrics_df["Scale"].str.contains("50K")].copy()
    order = [
        "E2: Linear Composed",
        "E2b: Delta Composed",
        "E1: Auto Edited Caption",
        "E3: Static RRF (E1+E2b)",
        "E4: Adaptive RRF (E1+E2b)",
    ]
    sub50 = sub50.set_index("Method").reindex(order).reset_index()
    labels = [
        "Linear Composition\n(Baseline)",
        "Delta-Text Composition\n(Path B)",
        "Auto Edited Caption\n(Path A)",
        "Equal-Weight RRF\n(Static Fusion)",
        "Adaptive Dual-Path RRF\n(MorphCLIP)",
    ]
    colors = [SILVER, "#94A3B8", SLATE, "#60A5FA", COBALT]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    fig.patch.set_facecolor("white")
    y = np.arange(len(labels))

    # Left: R@1 at 50K
    r1_vals = sub50["R@1"].to_numpy(dtype=float)
    bars1 = ax1.barh(y, r1_vals, height=0.56, color=colors, edgecolor="white")
    for bar, v, idx in zip(bars1, r1_vals, range(len(labels))):
        ax1.text(
            v + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            ha="left",
            fontsize=11,
            fontweight="bold" if idx == 4 else "normal",
            color=COBALT if idx == 4 else INK,
        )
    _style_axes(ax1)
    ax1.grid(axis="x", linestyle="--", linewidth=0.7, color=GRID)
    ax1.grid(axis="y", visible=False)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.5, color=INK)
    ax1.set_xlim(0, 11.2)
    ax1.set_xlabel("Recall@1 (%)", fontsize=10.5, color=INK_2)
    ax1.set_title("Recall@1 at 50,000 Images", fontsize=12, fontweight="bold", color=INK, loc="left", pad=10)

    # Right: MRR at 50K
    mrr_vals = sub50["MRR"].to_numpy(dtype=float)
    bars2 = ax2.barh(y, mrr_vals, height=0.56, color=colors, edgecolor="white")
    for bar, v, idx in zip(bars2, mrr_vals, range(len(labels))):
        ax2.text(
            v + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=11,
            fontweight="bold" if idx == 4 else "normal",
            color=COBALT if idx == 4 else INK,
        )
    _style_axes(ax2)
    ax2.grid(axis="x", linestyle="--", linewidth=0.7, color=GRID)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(0, 0.215)
    ax2.set_xlabel("Mean Reciprocal Rank (MRR)", fontsize=10.5, color=INK_2)
    ax2.set_title("MRR at 50,000 Images", fontsize=12, fontweight="bold", color=INK, loc="left", pad=10)

    fig.suptitle(
        "MorphCLIP Benchmark — 50,000 Real-World Images (CIRR + MS COCO, N = 200)",
        fontsize=14,
        fontweight="bold",
        color=INK,
        x=0.02,
        ha="left",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.5)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="vit_b_32")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.read_csv(RESULTS_DIR / f"cirr_50k_metrics_{args.backbone}.csv")
    latency_df = pd.read_csv(RESULTS_DIR / f"faiss_latency_{args.backbone}.csv")

    p1 = FIGURES_DIR / f"cirr_val_comparison_{args.backbone}.png"
    p2 = FIGURES_DIR / f"cirr_50k_scaling_{args.backbone}.png"
    p3 = FIGURES_DIR / "morphclip_50k_summary.png"
    plot_cirr_val_comparison(metrics_df, p1)
    plot_scaling_and_faiss(metrics_df, latency_df, p2)
    plot_linkedin_50k_card(metrics_df, p3)
    print(f"Saved figures:\n - {p1}\n - {p2}\n - {p3}")


if __name__ == "__main__":
    main()
