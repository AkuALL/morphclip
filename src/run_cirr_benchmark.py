"""Run full CIRR + 50K Scaling Stress-Test Benchmark (E1, E2, E2b, E3, E4) with Gemini captions.

Evaluates:
1. Standard CIRR Validation Benchmark (2.3K gallery): R@1, R@5, R@10, R@50, R_subset@1,2,3, MRR + 95% Bootstrap CI.
2. Scaling Stress-Test across 2.3K -> 21.5K -> 50K real-life images (Recall degradation + FAISS vs NumPy latency).
3. Algorithmic comparison:
   - E1:  Auto Edited Caption (Gemini 2.5 Flash)
   - E2:  Baseline Linear Composition (v_r + lam * v_mod)
   - E2b: Delta-Text Composition (v_r + lam * (v_edited - v_ref))
   - E3:  Static RRF (E1 + E2b, k=60)
   - E4:  Confidence-Weighted Adaptive RRF (E1 + E2b, k=60)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from caption_editor import DEFAULT_GEMINI_MODEL, GeminiCaptionEditor
from retrieval_engine import (
    HAS_FAISS,
    VectorSearchIndex,
    adaptive_rrf,
    compose_delta,
    compose_linear,
    compute_ranks,
    normalize_vec,
    static_rrf,
    summarize_ranks,
)

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

BACKBONES: dict[str, tuple[str, str]] = {
    "vit_b_32": ("ViT-B-32", "laion2b_s34b_b79k"),
    "vit_l_14": ("ViT-L-14", "laion2b_s32b_b82k"),
}


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _subset_rank(scores: np.ndarray, subset_indices: list[int], target_idx: int) -> int:
    """Compute 1-indexed rank of target_idx strictly within the 6-image CIRR subset."""
    sub_scores = np.array([scores[i] for i in subset_indices], dtype=np.float64)
    order = np.argsort(-sub_scores, kind="mergesort")
    ranked_ids = [subset_indices[int(pos)] for pos in order]
    return ranked_ids.index(target_idx) + 1


def benchmark_faiss_vs_numpy(
    embeddings: np.ndarray,
    sample_queries: np.ndarray,
    scales: list[tuple[str, int]],
    top_k: int = 50,
) -> pd.DataFrame:
    """Measure per-query top-K search latency for FAISS IndexFlatIP vs NumPy across scales."""
    rows = []
    for label, n in scales:
        sub_emb = np.ascontiguousarray(embeddings[:n], dtype=np.float32)
        np_idx = VectorSearchIndex(sub_emb, backend="numpy")
        # Warmup
        _ = np_idx.search_topk(sample_queries[0], top_k=top_k)

        t0 = time.perf_counter()
        for q in sample_queries:
            _ = np_idx.search_topk(q, top_k=top_k)
        np_ms = ((time.perf_counter() - t0) * 1000.0) / len(sample_queries)

        faiss_ms = None
        speedup = None
        if HAS_FAISS:
            fa_idx = VectorSearchIndex(sub_emb, backend="faiss")
            _ = fa_idx.search_topk(sample_queries[0], top_k=top_k)
            t1 = time.perf_counter()
            for q in sample_queries:
                _ = fa_idx.search_topk(q, top_k=top_k)
            faiss_ms = ((time.perf_counter() - t1) * 1000.0) / len(sample_queries)
            speedup = round(np_ms / max(faiss_ms, 1e-6), 2)

        rows.append(
            {
                "Scale": label,
                "Gallery Size": n,
                "NumPy Top-50 (ms)": round(np_ms, 3),
                "FAISS Top-50 (ms)": round(faiss_ms, 3) if faiss_ms is not None else None,
                "Speedup (x)": speedup,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CIRR + 50K Scaling Benchmark.")
    parser.add_argument("--backbone", choices=list(BACKBONES.keys()), default="vit_b_32")
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--gemini-model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--skip-gemini", action="store_true", help="Only use cached captions or fallback.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_path = ARTIFACTS_DIR / "cirr_50k_meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    n_val = int(meta["n_cirr_val"])
    n_cirr = int(meta["n_cirr_full"])
    n_50k = int(meta["n_total"])

    gallery_df = pd.read_csv(ARTIFACTS_DIR / "cirr_50k_index.csv")
    emb_path = ARTIFACTS_DIR / f"cirr_50k_{args.backbone}_embeddings.npy"
    gallery_emb = np.load(emb_path).astype(np.float32)

    queries_df = pd.read_csv(DATA_DIR / "cirr_queries.csv").head(args.num_queries).copy()
    id_to_idx: dict[str, int] = dict(zip(gallery_df["image_id"], gallery_df["gallery_idx"]))
    id_to_path: dict[str, Path] = {
        row["image_id"]: PROJECT_ROOT / row["image_path"]
        for _, row in gallery_df.iterrows()
    }

    # --- Step 1: Automated Gemini Caption Generation (with persistent JSON cache) ---
    editor = GeminiCaptionEditor(
        cache_path=ARTIFACTS_DIR / "caption_cache_cirr.json",
        model_name=args.gemini_model,
    )
    if not args.skip_gemini and not editor.has_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found! Please add GEMINI_API_KEY=... to .env and re-run "
            "(or pass --skip-gemini to test with cached/fallback captions)."
        )

    ref_captions: list[str] = []
    edited_captions: list[str] = []
    caption_sources: list[str] = []
    for _, row in tqdm(queries_df.iterrows(), total=len(queries_df), desc="Generating/loading Gemini captions"):
        ref_id = str(row["reference_image"])
        mod_text = str(row["modification_text"])
        with Image.open(id_to_path[ref_id]) as im:
            if args.skip_gemini:
                res = editor.generate_or_fallback(im, mod_text, domain="real_life", image_id=ref_id)
            else:
                res = editor.generate(im, mod_text, domain="real_life", image_id=ref_id)
        ref_captions.append(res["reference_caption"])
        edited_captions.append(res["edited_caption"])
        caption_sources.append(res["source"])

    queries_df["reference_caption"] = ref_captions
    queries_df["edited_caption"] = edited_captions
    queries_df["caption_source"] = caption_sources
    queries_df.to_csv(RESULTS_DIR / "cirr_queries_with_captions.csv", index=False)
    print(f"Caption sources: {pd.Series(caption_sources).value_counts().to_dict()}")

    # --- Step 2: Encode all query vectors once with CLIP ---
    model_name, pretrained_tag = BACKBONES[args.backbone]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained_tag, device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    def encode_texts(texts: list[str], batch_size: int = 128) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                toks = tokenizer(texts[i : i + batch_size]).to(device)
                feats = model.encode_text(toks).float()
                feats = feats / feats.norm(dim=-1, keepdim=True)
                outs.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    v_edited = encode_texts(edited_captions)
    v_ref_txt = encode_texts(ref_captions)
    v_mod = encode_texts(queries_df["modification_text"].tolist())

    # Reference image embeddings are already precomputed in gallery_emb!
    ref_indices = [id_to_idx[str(r)] for r in queries_df["reference_image"]]
    tgt_indices = [id_to_idx[str(t)] for t in queries_df["target_image"]]
    subset_lists = [
        [id_to_idx[m] for m in str(s).split(";")]
        for s in queries_df["subset_members"]
    ]

    v_r_all = gallery_emb[ref_indices]
    q_e1_all = v_edited
    q_e2_all = np.stack([compose_linear(v_r_all[i], v_mod[i], lam=args.lam) for i in range(len(queries_df))])
    q_e2b_all = np.stack(
        [compose_delta(v_r_all[i], v_ref_txt[i], v_edited[i], lam=args.lam) for i in range(len(queries_df))]
    )

    # --- Step 3: Evaluate across 3 Gallery Scales: 2.3K (CIRR Val) -> 21.5K (CIRR Full) -> 50K (+COCO) ---
    scales = [
        ("CIRR Val (2.3K)", n_val),
        ("CIRR Full (21.5K)", n_cirr),
        ("CIRR + COCO (50K)", n_50k),
    ]

    scaling_rows: list[dict[str, object]] = []
    val_detail_rows: list[dict[str, object]] = []

    for scale_label, n_gal in scales:
        sub_emb = gallery_emb[:n_gal]
        method_ranks: dict[str, list[int]] = {
            "E1: Auto Edited Caption": [],
            "E2: Linear Composed": [],
            "E2b: Delta Composed": [],
            "E3: Static RRF (E1+E2b)": [],
            "E4: Adaptive RRF (E1+E2b)": [],
        }
        subset_ranks: dict[str, list[int]] = {m: [] for m in method_ranks}

        for i in range(len(queries_df)):
            ref_idx = ref_indices[i]
            tgt_idx = tgt_indices[i]
            sub_ids = subset_lists[i]

            # Score all items in current gallery prefix & exclude reference image (standard CIRR protocol)
            s_e1 = sub_emb @ q_e1_all[i]
            s_e2 = sub_emb @ q_e2_all[i]
            s_e2b = sub_emb @ q_e2b_all[i]
            s_e1[ref_idx] = -np.inf
            s_e2[ref_idx] = -np.inf
            s_e2b[ref_idx] = -np.inf

            _, r_e1 = compute_ranks(s_e1)
            _, r_e2 = compute_ranks(s_e2)
            _, r_e2b = compute_ranks(s_e2b)

            s_e3 = static_rrf(r_e1, r_e2b, k=args.rrf_k)
            s_e3[ref_idx] = -np.inf
            _, r_e3 = compute_ranks(s_e3)

            s_e4, w_a, w_b = adaptive_rrf(s_e1, s_e2b, r_e1, r_e2b, k=args.rrf_k)
            s_e4[ref_idx] = -np.inf
            _, r_e4 = compute_ranks(s_e4)

            method_ranks["E1: Auto Edited Caption"].append(int(r_e1[tgt_idx]))
            method_ranks["E2: Linear Composed"].append(int(r_e2[tgt_idx]))
            method_ranks["E2b: Delta Composed"].append(int(r_e2b[tgt_idx]))
            method_ranks["E3: Static RRF (E1+E2b)"].append(int(r_e3[tgt_idx]))
            method_ranks["E4: Adaptive RRF (E1+E2b)"].append(int(r_e4[tgt_idx]))

            if n_gal == n_val:
                # Standard CIRR 6-image subset evaluation (R_subset@1,2,3)
                subset_ranks["E1: Auto Edited Caption"].append(_subset_rank(s_e1, sub_ids, tgt_idx))
                subset_ranks["E2: Linear Composed"].append(_subset_rank(s_e2, sub_ids, tgt_idx))
                subset_ranks["E2b: Delta Composed"].append(_subset_rank(s_e2b, sub_ids, tgt_idx))
                subset_ranks["E3: Static RRF (E1+E2b)"].append(_subset_rank(s_e3, sub_ids, tgt_idx))
                subset_ranks["E4: Adaptive RRF (E1+E2b)"].append(_subset_rank(s_e4, sub_ids, tgt_idx))

                val_detail_rows.append(
                    {
                        "query_id": queries_df.iloc[i]["query_id"],
                        "reference_image": queries_df.iloc[i]["reference_image"],
                        "target_image": queries_df.iloc[i]["target_image"],
                        "modification_text": queries_df.iloc[i]["modification_text"],
                        "reference_caption": ref_captions[i],
                        "edited_caption": edited_captions[i],
                        "rank_e1": int(r_e1[tgt_idx]),
                        "rank_e2": int(r_e2[tgt_idx]),
                        "rank_e2b": int(r_e2b[tgt_idx]),
                        "rank_e3": int(r_e3[tgt_idx]),
                        "rank_e4": int(r_e4[tgt_idx]),
                        "weight_a": w_a,
                        "weight_b": w_b,
                    }
                )

        for method_name, r_list in method_ranks.items():
            row_metrics: dict[str, object] = {
                "Scale": scale_label,
                "Gallery Size": n_gal,
                "Method": method_name,
            }
            row_metrics.update(summarize_ranks(r_list, ks=(1, 5, 10, 50), n_bootstrap=1000))
            if n_gal == n_val:
                sub_arr = np.asarray(subset_ranks[method_name], dtype=np.float64)
                for sk in (1, 2, 3):
                    row_metrics[f"R_sub@{sk}"] = round(float(np.mean(sub_arr <= sk) * 100.0), 2)
            scaling_rows.append(row_metrics)

    scaling_df = pd.DataFrame(scaling_rows)
    scaling_df.to_csv(RESULTS_DIR / f"cirr_50k_metrics_{args.backbone}.csv", index=False)

    val_detail_df = pd.DataFrame(val_detail_rows)
    val_detail_df.to_csv(RESULTS_DIR / f"cirr_val_details_{args.backbone}.csv", index=False)

    # --- Step 4: FAISS vs NumPy Latency Benchmark across 2.3K -> 21.5K -> 50K ---
    latency_df = benchmark_faiss_vs_numpy(gallery_emb, q_e1_all[:100], scales=scales, top_k=50)
    latency_df.to_csv(RESULTS_DIR / f"faiss_latency_{args.backbone}.csv", index=False)

    print(f"\n=== CIRR + 50K Scaling Results ({args.backbone}, N={len(queries_df)}) ===")
    cols = ["Scale", "Method", "R@1", "R@5", "R@10", "R@50", "MRR", "R_sub@1", "R_sub@2", "R_sub@3"]
    avail_cols = [c for c in cols if c in scaling_df.columns]
    print(scaling_df[avail_cols].to_string(index=False))

    print("\n=== FAISS vs NumPy Top-50 Search Latency ===")
    print(latency_df.to_string(index=False))


if __name__ == "__main__":
    main()
