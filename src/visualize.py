"""Generate comparison charts, retrieval example grids, and failure analysis figures."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

SUCCESS_IDS = ["Q014", "Q016", "Q007", "Q004", "Q010"]
FAILURE_CASES = [
    ("Q001", "Fusion degradation: E2 anchored on peach ref (#104), pulling E1 (#1) down to #23"),
    ("Q006", "Attribute/style shift: collared black shirt -> casual blue graphic tee (E2=#4686)"),
    ("Q029", "Negation & domain noise: leather bag ref + 'not a bag' ignored by CLIP (E3=#3008)"),
]


def plot_method_comparison(
    metrics_df: pd.DataFrame, ablation_df: pd.DataFrame, out_path: Path
) -> None:
    """Plot Recall@K, MRR, and lambda ablation across methods."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.patch.set_facecolor("white")

    colors = ["#2563EB", "#D97706", "#059669"]
    methods = metrics_df["Method"].tolist()

    # Panel 1: Recall@1, Recall@5, Recall@10 (%)
    ax = axes[0]
    recall_cols = ["R@1", "R@5", "R@10"]
    x = np.arange(len(recall_cols))
    width = 0.25
    for i, (_, row) in enumerate(metrics_df.iterrows()):
        vals = [row[c] for c in recall_cols]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=row["Method"], color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(recall_cols, fontsize=10)
    ax.set_ylabel("Recall (%)", fontsize=10)
    ax.set_ylim(0, max(metrics_df["R@10"].max() + 8, 42))
    ax.set_title("Retrieval Recall@K (N=30, Gallery=6,346)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel 2: MRR Comparison
    ax = axes[1]
    mrr_vals = metrics_df["MRR"].tolist()
    bars = ax.bar(methods, mrr_vals, width=0.52, color=colors)
    for b, v in zip(bars, mrr_vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.004,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Mean Reciprocal Rank (MRR)", fontsize=10)
    ax.set_ylim(0, max(mrr_vals) + 0.045)
    ax.set_title("MRR Comparison", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Lambda Ablation (R@5 and R@10)
    ax = axes[2]
    lambdas = sorted(ablation_df["lambda"].unique())
    e2_sub = ablation_df[ablation_df["Method"] == "Composed Embedding"].sort_values("lambda")
    e3_sub = ablation_df[ablation_df["Method"] == "Dual-Path + RRF"].sort_values("lambda")

    ax.plot(lambdas, e3_sub["R@5"], marker="o", linewidth=2.2, color="#059669", label="RRF R@5")
    ax.plot(lambdas, e3_sub["R@10"], marker="s", linewidth=2.2, linestyle="--", color="#047857", label="RRF R@10")
    ax.plot(lambdas, e2_sub["R@5"], marker="o", linewidth=2.0, color="#D97706", label="Composed R@5")
    ax.plot(lambdas, e2_sub["R@10"], marker="s", linewidth=2.0, linestyle="--", color="#B45309", label="Composed R@10")

    for lx, y in zip(lambdas, e3_sub["R@5"]):
        ax.annotate(f"{y:.1f}%", (lx, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#059669", fontweight="bold")
    for lx, y in zip(lambdas, e3_sub["R@10"]):
        ax.annotate(f"{y:.1f}%", (lx, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#047857", fontweight="bold")

    ax.set_xticks(lambdas)
    ax.set_xlabel("Composition Weight (lambda)", fontsize=10)
    ax.set_ylabel("Recall (%)", fontsize=10)
    ax.set_ylim(0, max(ablation_df["R@10"].max() + 9, 44))
    ax.set_title("Lambda Sensitivity (Val Subset)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8, loc="lower right")

    fig.suptitle(
        "WISER-Inspired Dual-Path CLIP (ViT-B/32) on FashionIQ Shirt Validation",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def add_border(ax: plt.Axes, color: str, linewidth: float = 3.0) -> None:
    rect = patches.Rectangle(
        (0, 0),
        1,
        1,
        transform=ax.transAxes,
        fill=False,
        edgecolor=color,
        linewidth=linewidth,
        clip_on=False,
    )
    ax.add_patch(rect)


def render_query_grid(
    rows_df: pd.DataFrame,
    id_to_path: dict[str, Path],
    out_path: Path,
    title: str,
    notes_map: dict[str, str] | None = None,
) -> None:
    """Render rows of [Reference | Query Details | Target | Top-1..5 RRF]."""
    n_rows = len(rows_df)
    n_cols = 8  # Ref, Text, Target, Top1..Top5
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(20, 3.25 * n_rows),
        gridspec_kw={"width_ratios": [1.0, 1.55, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]},
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.patch.set_facecolor("white")

    col_headers = [
        "Reference Image",
        "Query & Rank Summary",
        "Ground-Truth Target",
        "RRF Top-1",
        "RRF Top-2",
        "RRF Top-3",
        "RRF Top-4",
        "RRF Top-5",
    ]

    for r_idx, (_, row) in enumerate(rows_df.iterrows()):
        qid = row["query_id"]
        ref_id = row["reference_image"]
        tgt_id = row["target_image"]
        top5 = str(row["top5_e3"]).split(";")

        # Col 0: Reference image
        ax_ref = axes[r_idx, 0]
        with Image.open(id_to_path[ref_id]) as im:
            ax_ref.imshow(im.convert("RGB"))
        ax_ref.set_xticks([])
        ax_ref.set_yticks([])
        add_border(ax_ref, "#64748B", 1.8)
        ax_ref.set_xlabel(ref_id, fontsize=7.5)

        # Col 1: Query info box
        ax_txt = axes[r_idx, 1]
        ax_txt.axis("off")
        mod_wrapped = textwrap.fill(f"Mod: {row['modification_text']}", width=30)
        edit_wrapped = textwrap.fill(f"Edited: {row['edited_caption']}", width=30)
        info_lines = [
            f"{qid} [{row['attribute_category']}]",
            mod_wrapped,
            edit_wrapped,
            f"Target Rank -> E1: #{row['rank_e1']} | E2: #{row['rank_e2']} | E3: #{row['rank_e3']}",
        ]
        if notes_map and qid in notes_map:
            info_lines.append(textwrap.fill(f"Note: {notes_map[qid]}", width=30))
        ax_txt.text(
            0.02,
            0.95,
            "\n\n".join(info_lines),
            va="top",
            ha="left",
            fontsize=7.8,
            family="sans-serif",
            transform=ax_txt.transAxes,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )

        # Col 2: Ground-Truth Target
        ax_tgt = axes[r_idx, 2]
        with Image.open(id_to_path[tgt_id]) as im:
            ax_tgt.imshow(im.convert("RGB"))
        ax_tgt.set_xticks([])
        ax_tgt.set_yticks([])
        add_border(ax_tgt, "#2563EB", 2.5)
        ax_tgt.set_xlabel(f"{tgt_id} (GT)", fontsize=7.5, color="#1D4ED8", fontweight="bold")

        # Cols 3..7: Top-5 RRF results
        for k in range(5):
            ax_k = axes[r_idx, 3 + k]
            cand_id = top5[k]
            with Image.open(id_to_path[cand_id]) as im:
                ax_k.imshow(im.convert("RGB"))
            ax_k.set_xticks([])
            ax_k.set_yticks([])
            if cand_id == tgt_id:
                add_border(ax_k, "#16A34A", 3.5)
                ax_k.set_xlabel(f"{cand_id} [MATCH]", fontsize=7.5, color="#15803D", fontweight="bold")
            elif cand_id == ref_id:
                add_border(ax_k, "#EA580C", 2.5)
                ax_k.set_xlabel(f"{cand_id} [REF]", fontsize=7.5, color="#C2410C")
            else:
                add_border(ax_k, "#CBD5E1", 1.2)
                ax_k.set_xlabel(cand_id, fontsize=7.5)

        if r_idx == 0:
            for c_idx, h in enumerate(col_headers):
                axes[0, c_idx].set_title(h, fontsize=9.5, fontweight="bold", pad=8)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.read_csv(RESULTS_DIR / "metrics.csv")
    ablation_df = pd.read_csv(RESULTS_DIR / "lambda_ablation.csv")
    results_df = pd.read_csv(RESULTS_DIR / "retrieval_results.csv")
    gallery_df = pd.read_csv(ARTIFACTS_DIR / "gallery_index.csv")

    id_to_path: dict[str, Path] = {
        row["image_id"]: PROJECT_ROOT / row["image_path"]
        for _, row in gallery_df.iterrows()
    }

    # 1. Method comparison & lambda ablation
    plot_method_comparison(metrics_df, ablation_df, FIGURES_DIR / "method_comparison.png")

    # 2. Five diverse retrieval examples
    success_df = (
        results_df.set_index("query_id").loc[SUCCESS_IDS].reset_index()
    )
    render_query_grid(
        success_df,
        id_to_path,
        FIGURES_DIR / "retrieval_examples.png",
        title="Dual-Path + RRF Retrieval Examples (5 Diverse Shirt Validation Queries)",
    )

    # 3. Three failure / degradation cases
    fail_ids = [qid for qid, _ in FAILURE_CASES]
    fail_notes = {qid: note for qid, note in FAILURE_CASES}
    fail_df = results_df.set_index("query_id").loc[fail_ids].reset_index()
    render_query_grid(
        fail_df,
        id_to_path,
        FIGURES_DIR / "failure_analysis.png",
        title="Error Analysis: Failure Cases & Negative Fusion Examples",
        notes_map=fail_notes,
    )

    print("Saved figures to", FIGURES_DIR)


if __name__ == "__main__":
    main()
