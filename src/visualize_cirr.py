"""Generate publication-grade figures for the CIRR + 50K Scaling Benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

METHOD_SHORT = {
    "E1: Auto Edited Caption": "Auto\nCaption",
    "E2: Linear Composed": "Linear\nComposition",
    "E2b: Delta Composed": "Delta-Text\nComposition",
    "E3: Static RRF (E1+E2b)": "Equal-Weight\nRRF",
    "E4: Adaptive RRF (E1+E2b)": "Adaptive\nRRF",
}

METHOD_LEGEND = {
    "E1: Auto Edited Caption": "Auto Edited Caption",
    "E2: Linear Composed": "Linear Composition (v_r + v_t)",
    "E2b: Delta Composed": "Delta-Text Composition (v_r + Δv_t)",
    "E3: Static RRF (E1+E2b)": "Equal-Weight Dual-Path RRF",
    "E4: Adaptive RRF (E1+E2b)": "Adaptive Dual-Path RRF",
}

PALETTE = ["#3B82F6", "#94A3B8", "#F59E0B", "#10B981", "#6366F1"]


def plot_cirr_val_comparison(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of CIRR Val (2.3K) Recall@K with 95% Bootstrap CI + R_subset@1,2,3."""
    val_df = metrics_df[metrics_df["Scale"].str.contains("2.3K")].copy()
    methods = val_df["Method"].tolist()
    short_labels = [METHOD_SHORT.get(m, m) for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6))
    fig.patch.set_facecolor("white")

    # Left: Global Recall@1, @5, @10 with 95% CI error bars
    x = np.arange(len(methods))
    w = 0.25
    for offset, (col, ci_col, label, color) in enumerate(
        [
            ("R@1", "R@1_ci95", "Recall@1", "#2563EB"),
            ("R@5", "R@5_ci95", "Recall@5", "#10B981"),
            ("R@10", "R@10_ci95", "Recall@10", "#6366F1"),
        ]
    ):
        vals = val_df[col].to_numpy(dtype=float)
        errs = val_df[ci_col].to_numpy(dtype=float) if ci_col in val_df.columns else None
        bars = ax1.bar(
            x + (offset - 1) * w,
            vals,
            width=w,
            yerr=errs,
            capsize=3,
            label=label,
            color=color,
            alpha=0.9,
            edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + (errs[0] if errs is not None else 0) + 1.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax1.set_title("CIRR Val (2.3K Gallery) — Global Recall@K (±95% Bootstrap CI)", fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylabel("Recall (%)")
    ax1.set_ylim(0, max(100, val_df["R@10"].max() + 15))
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    # Right: Fine-grained 6-image Subset Recall (R_sub@1, @2, @3)
    for offset, (col, label, color) in enumerate(
        [
            ("R_sub@1", "R_subset@1", "#F59E0B"),
            ("R_sub@2", "R_subset@2", "#EC4899"),
            ("R_sub@3", "R_subset@3", "#8B5CF6"),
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
            alpha=0.9,
            edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax2.set_title("CIRR Fine-Grained 6-Image Subset Recall (R_subset@K)", fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.5)
    ax2.set_ylabel("Subset Recall (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_scaling_and_faiss(metrics_df: pd.DataFrame, latency_df: pd.DataFrame, out_path: Path) -> None:
    """Two-panel scaling figure: Recall@10 degradation (2.3K->21.5K->50K) + FAISS vs NumPy latency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.patch.set_facecolor("white")

    scale_order = ["CIRR Val (2.3K)", "CIRR Full (21.5K)", "CIRR + COCO (50K)"]
    x_pos = np.arange(len(scale_order))

    for idx, method in enumerate(metrics_df["Method"].unique()):
        sub = metrics_df[metrics_df["Method"] == method].set_index("Scale").reindex(scale_order)
        y = sub["R@10"].to_numpy(dtype=float)
        ax1.plot(
            x_pos,
            y,
            marker="o",
            linewidth=2.4 if "Adaptive" in method else 1.8,
            label=METHOD_LEGEND.get(method, method),
            color=PALETTE[idx % len(PALETTE)],
        )
        for xi, yi in zip(x_pos, y):
            if np.isfinite(yi):
                ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

    ax1.set_title("Scaling Stress-Test: Recall@10 Across 2.3K → 50K Real-Life Images", fontweight="bold", pad=10)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(scale_order, fontsize=9)
    ax1.set_ylabel("Recall@10 (%)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, frameon=False)

    # Right: FAISS vs NumPy latency
    lat = latency_df.set_index("Scale").reindex(scale_order).reset_index()
    w = 0.34
    ax2.bar(x_pos - w / 2, lat["NumPy Top-50 (ms)"], width=w, label="Brute-Force NumPy", color="#94A3B8")
    if lat["FAISS Top-50 (ms)"].notna().all():
        ax2.bar(x_pos + w / 2, lat["FAISS Top-50 (ms)"], width=w, label="FAISS IndexFlatIP", color="#2563EB")
        for xi, (np_v, fa_v, sp) in enumerate(
            zip(lat["NumPy Top-50 (ms)"], lat["FAISS Top-50 (ms)"], lat["Speedup (x)"])
        ):
            ax2.text(xi - w / 2, np_v + 0.15, f"{np_v:.2f}ms", ha="center", fontsize=8)
            ax2.text(xi + w / 2, fa_v + 0.15, f"{fa_v:.2f}ms\n({sp:.1f}×)", ha="center", fontsize=8, fontweight="bold", color="#1D4ED8")

    ax2.set_title("Vector Search Latency: FAISS vs NumPy (Top-50 Query)", fontweight="bold", pad=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(scale_order, fontsize=9)
    ax2.set_ylabel("Avg. Latency per Query (ms)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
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
    plot_cirr_val_comparison(metrics_df, p1)
    plot_scaling_and_faiss(metrics_df, latency_df, p2)
    print(f"Saved figures:\n - {p1}\n - {p2}")


if __name__ == "__main__":
    main()
