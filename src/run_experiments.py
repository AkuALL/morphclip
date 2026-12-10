"""Run E1 (Edited Caption), E2 (Composed Embedding), E3 (Dual-Path + RRF), and lambda ablation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"

MODEL_NAME = "ViT-B-32"
PRETRAINED_TAG = "laion2b_s34b_b79k"
RRF_K = 60
DEFAULT_LAMBDA = 1.0
ABLATION_LAMBDAS = [0.5, 1.0, 1.5]


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def compute_ranks(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return descending sorted indices and 1-indexed ranks for every gallery item."""
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return order, ranks


def summarize_metrics(ranks: list[int], avg_time_ms: float, method_name: str) -> dict[str, object]:
    arr = np.asarray(ranks, dtype=np.float64)
    return {
        "Method": method_name,
        "R@1": round(float(np.mean(arr <= 1) * 100.0), 2),
        "R@5": round(float(np.mean(arr <= 5) * 100.0), 2),
        "R@10": round(float(np.mean(arr <= 10) * 100.0), 2),
        "MRR": round(float(np.mean(1.0 / arr)), 4),
        "Avg. Retrieval Time (ms)": round(avg_time_ms, 3),
        "Mean Rank": round(float(np.mean(arr)), 2),
        "Median Rank": round(float(np.median(arr)), 2),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    gallery_df = pd.read_csv(ARTIFACTS_DIR / "gallery_index.csv")
    gallery_emb = np.load(ARTIFACTS_DIR / "gallery_embeddings.npy").astype(np.float32)
    queries_df = pd.read_csv(DATA_DIR / "queries.csv")

    id_to_idx: dict[str, int] = dict(zip(gallery_df["image_id"], gallery_df["gallery_idx"]))
    idx_to_id: dict[int, str] = dict(zip(gallery_df["gallery_idx"], gallery_df["image_id"]))
    id_to_path: dict[str, Path] = {
        row["image_id"]: PROJECT_ROOT / row["image_path"]
        for _, row in gallery_df.iterrows()
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED_TAG, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)

    # Warmup both image and text encoders before timing
    with torch.no_grad():
        dummy_img = torch.zeros((1, 3, 224, 224), device=device)
        dummy_txt = tokenizer(["a blue shirt"]).to(device)
        _ = model.encode_image(dummy_img)
        _ = model.encode_text(dummy_txt)
        sync(device)

    per_query_rows: list[dict[str, object]] = []
    # Also store encoded q_A, v_r, v_t for clean lambda ablation
    cached_vecs: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []

    e1_times_ms, e2_times_ms, e3_times_ms = [], [], []
    e1_embed_ms, e1_search_ms = [], []
    e2_embed_ms, e2_search_ms = [], []
    e3_rrf_ms = []

    with torch.no_grad():
        for _, row in queries_df.iterrows():
            qid = row["query_id"]
            ref_id = row["reference_image"]
            tgt_id = row["target_image"]
            ref_idx = id_to_idx[ref_id]
            tgt_idx = id_to_idx[tgt_id]

            # --- Path A: Edited Caption Retrieval (E1) ---
            sync(device)
            t0 = time.perf_counter()
            tokens_a = tokenizer([row["edited_caption"]]).to(device)
            feat_a = model.encode_text(tokens_a)
            feat_a = feat_a / feat_a.norm(dim=-1, keepdim=True)
            q_a = feat_a[0].cpu().numpy().astype(np.float32)
            sync(device)
            t_embed_a = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            scores_a = gallery_emb @ q_a
            order_a, ranks_a = compute_ranks(scores_a)
            t_search_a = (time.perf_counter() - t1) * 1000.0

            e1_embed_ms.append(t_embed_a)
            e1_search_ms.append(t_search_a)
            e1_times_ms.append(t_embed_a + t_search_a)

            # --- Path B: Image-Text Composed Embedding (E2, lambda=1.0) ---
            with Image.open(id_to_path[ref_id]) as img:
                img_tensor = preprocess(img.convert("RGB")).unsqueeze(0)

            sync(device)
            t2 = time.perf_counter()
            img_tensor = img_tensor.to(device)
            tokens_b = tokenizer([row["modification_text"]]).to(device)
            feat_r = model.encode_image(img_tensor)
            feat_r = feat_r / feat_r.norm(dim=-1, keepdim=True)
            feat_t = model.encode_text(tokens_b)
            feat_t = feat_t / feat_t.norm(dim=-1, keepdim=True)
            v_r = feat_r[0].cpu().numpy().astype(np.float32)
            v_t = feat_t[0].cpu().numpy().astype(np.float32)
            q_b = v_r + DEFAULT_LAMBDA * v_t
            q_b = q_b / np.linalg.norm(q_b)
            sync(device)
            t_embed_b = (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            scores_b = gallery_emb @ q_b
            order_b, ranks_b = compute_ranks(scores_b)
            t_search_b = (time.perf_counter() - t3) * 1000.0

            e2_embed_ms.append(t_embed_b)
            e2_search_ms.append(t_search_b)
            e2_times_ms.append(t_embed_b + t_search_b)

            # --- Fusion: Reciprocal Rank Fusion (E3, k=60) ---
            t4 = time.perf_counter()
            rrf_scores = 1.0 / (RRF_K + ranks_a.astype(np.float64)) + 1.0 / (
                RRF_K + ranks_b.astype(np.float64)
            )
            order_rrf, ranks_rrf = compute_ranks(rrf_scores)
            t_rrf = (time.perf_counter() - t4) * 1000.0

            e3_rrf_ms.append(t_rrf)
            e3_times_ms.append(t_embed_a + t_search_a + t_embed_b + t_search_b + t_rrf)

            cached_vecs.append((q_a, v_r, v_t, ref_idx, tgt_idx))

            top5_e1 = [idx_to_id[int(i)] for i in order_a[:5]]
            top5_e2 = [idx_to_id[int(i)] for i in order_b[:5]]
            top5_e3 = [idx_to_id[int(i)] for i in order_rrf[:5]]

            per_query_rows.append(
                {
                    "query_id": qid,
                    "attribute_category": row["attribute_category"],
                    "reference_image": ref_id,
                    "target_image": tgt_id,
                    "modification_text": row["modification_text"],
                    "edited_caption": row["edited_caption"],
                    "rank_e1": int(ranks_a[tgt_idx]),
                    "rank_e2": int(ranks_b[tgt_idx]),
                    "rank_e3": int(ranks_rrf[tgt_idx]),
                    "ref_rank_e2": int(ranks_b[ref_idx]),
                    "ref_rank_e3": int(ranks_rrf[ref_idx]),
                    "top5_e1": ";".join(top5_e1),
                    "top5_e2": ";".join(top5_e2),
                    "top5_e3": ";".join(top5_e3),
                }
            )

    results_df = pd.DataFrame(per_query_rows)
    results_df.to_csv(RESULTS_DIR / "retrieval_results.csv", index=False)

    metrics_rows = [
        summarize_metrics(results_df["rank_e1"].tolist(), float(np.mean(e1_times_ms)), "Edited Caption"),
        summarize_metrics(results_df["rank_e2"].tolist(), float(np.mean(e2_times_ms)), "Composed Embedding"),
        summarize_metrics(results_df["rank_e3"].tolist(), float(np.mean(e3_times_ms)), "Dual-Path + RRF"),
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)

    # --- Optional P2: Lambda Ablation on validation subset ---
    ablation_rows: list[dict[str, object]] = []
    for lam in ABLATION_LAMBDAS:
        lam_e2_ranks, lam_e3_ranks = [], []
        for q_a, v_r, v_t, _, tgt_idx in cached_vecs:
            scores_a = gallery_emb @ q_a
            _, ranks_a = compute_ranks(scores_a)

            q_b = v_r + lam * v_t
            q_b = q_b / np.linalg.norm(q_b)
            scores_b = gallery_emb @ q_b
            _, ranks_b = compute_ranks(scores_b)

            rrf_scores = 1.0 / (RRF_K + ranks_a.astype(np.float64)) + 1.0 / (
                RRF_K + ranks_b.astype(np.float64)
            )
            _, ranks_rrf = compute_ranks(rrf_scores)

            lam_e2_ranks.append(int(ranks_b[tgt_idx]))
            lam_e3_ranks.append(int(ranks_rrf[tgt_idx]))

        for name, r_list in [("Composed Embedding", lam_e2_ranks), ("Dual-Path + RRF", lam_e3_ranks)]:
            arr = np.asarray(r_list, dtype=np.float64)
            ablation_rows.append(
                {
                    "lambda": lam,
                    "Method": name,
                    "R@1": round(float(np.mean(arr <= 1) * 100.0), 2),
                    "R@5": round(float(np.mean(arr <= 5) * 100.0), 2),
                    "R@10": round(float(np.mean(arr <= 10) * 100.0), 2),
                    "MRR": round(float(np.mean(1.0 / arr)), 4),
                    "Mean Rank": round(float(np.mean(arr)), 2),
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(RESULTS_DIR / "lambda_ablation.csv", index=False)

    # Update timing_stats.json with detailed per-stage latency breakdown
    stats_path = ARTIFACTS_DIR / "timing_stats.json"
    with stats_path.open("r", encoding="utf-8") as f:
        stats = json.load(f)
    stats.update(
        {
            "num_queries": int(len(queries_df)),
            "rrf_k": RRF_K,
            "default_lambda": DEFAULT_LAMBDA,
            "e1_avg_query_embed_ms": round(float(np.mean(e1_embed_ms)), 3),
            "e1_avg_similarity_search_ms": round(float(np.mean(e1_search_ms)), 3),
            "e1_avg_total_ms": round(float(np.mean(e1_times_ms)), 3),
            "e2_avg_query_embed_ms": round(float(np.mean(e2_embed_ms)), 3),
            "e2_avg_similarity_search_ms": round(float(np.mean(e2_search_ms)), 3),
            "e2_avg_total_ms": round(float(np.mean(e2_times_ms)), 3),
            "e3_avg_rrf_fusion_ms": round(float(np.mean(e3_rrf_ms)), 3),
            "e3_avg_total_ms": round(float(np.mean(e3_times_ms)), 3),
        }
    )
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n=== Main Experiment Results (FashionIQ Shirt Val, N=30, Gallery=6346) ===")
    print(metrics_df.to_string(index=False))

    print("\n=== Lambda Ablation (Validation Subset) ===")
    print(ablation_df.to_string(index=False))

    print("\n=== Reference-Image Dominance in Path B (lambda=1.0) ===")
    print(
        f"Ref ranked #1 in E2: {(results_df['ref_rank_e2'] == 1).sum()} / {len(results_df)} "
        f"| Mean ref rank in E2: {results_df['ref_rank_e2'].mean():.2f}"
    )
    print(
        f"Ref ranked #1 in E3: {(results_df['ref_rank_e3'] == 1).sum()} / {len(results_df)} "
        f"| Mean ref rank in E3: {results_df['ref_rank_e3'].mean():.2f}"
    )

    print("\n=== Attribute Category Breakdown (MRR / Mean Rank) ===")
    cat_summary = (
        results_df.assign(
            mrr_e1=1.0 / results_df["rank_e1"],
            mrr_e2=1.0 / results_df["rank_e2"],
            mrr_e3=1.0 / results_df["rank_e3"],
        )
        .groupby("attribute_category")[["mrr_e1", "mrr_e2", "mrr_e3", "rank_e1", "rank_e2", "rank_e3"]]
        .mean()
        .round(4)
    )
    print(cat_summary.to_string())


if __name__ == "__main__":
    main()
