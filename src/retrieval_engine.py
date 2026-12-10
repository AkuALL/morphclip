"""Core retrieval, composition, adaptive fusion, FAISS indexing, and metric utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False


def normalize_vec(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or 2D row-matrix into float32."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def compute_ranks(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return descending sorted indices and 1-indexed ranks for every gallery item."""
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return order, ranks


def compose_linear(v_r: np.ndarray, v_t: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Baseline E2: linear image-text composition Norm(v_r + lam * v_t)."""
    return normalize_vec(normalize_vec(v_r) + float(lam) * normalize_vec(v_t))


def compose_delta(
    v_r: np.ndarray,
    v_ref_txt: np.ndarray,
    v_edited_txt: np.ndarray,
    lam: float = 1.0,
) -> np.ndarray:
    """E2b: modality-gap-aware delta composition Norm(v_r + lam * (v_edited - v_ref)).

    Subtracting the reference text embedding from the edited text embedding cancels
    the shared text-modality offset and suppresses unchanged/replaced reference traits.
    """
    delta = normalize_vec(v_edited_txt) - normalize_vec(v_ref_txt)
    return normalize_vec(normalize_vec(v_r) + float(lam) * delta)


def static_rrf(ranks_a: np.ndarray, ranks_b: np.ndarray, k: int = 60) -> np.ndarray:
    """Standard Reciprocal Rank Fusion with equal weights."""
    return 1.0 / (k + ranks_a.astype(np.float64)) + 1.0 / (k + ranks_b.astype(np.float64))


def compute_path_confidence(scores: np.ndarray, top_k_head: int = 5, top_m_bg: int = 100) -> float:
    """Scale-invariant peakedness confidence of a retrieval path's score distribution.

    Measures how sharply the top-k_head scores rise above the top-m_bg candidate pool
    (z-score margin). Because CLIP image-image and text-image similarities live on
    different numerical ranges, standardizing by the local pool std avoids modality bias.
    """
    finite = scores[np.isfinite(scores)]
    if finite.size < 2:
        return 0.0
    m = min(top_m_bg, int(finite.size))
    # Partition top-m scores without sorting the full gallery
    if m < finite.size:
        top_m = np.partition(finite, finite.size - m)[-m:]
    else:
        top_m = finite
    top_m_sorted = np.sort(top_m)[::-1]
    k_head = min(top_k_head, len(top_m_sorted))
    head_mean = float(np.mean(top_m_sorted[:k_head]))
    bg_mean = float(np.mean(top_m_sorted))
    bg_std = float(np.std(top_m_sorted))
    if bg_std < 1e-8:
        return 0.0
    return max(0.0, (head_mean - bg_mean) / bg_std)


def adaptive_rrf(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    ranks_a: np.ndarray,
    ranks_b: np.ndarray,
    k: int = 60,
    temperature: float = 0.75,
    min_weight: float = 0.20,
    max_weight: float = 0.80,
) -> tuple[np.ndarray, float, float]:
    """Confidence-Weighted Adaptive RRF (E4).

    Dynamically shifts fusion weight toward whichever path exhibits a sharper,
    more confident top-candidate margin, mitigating negative fusion trade-offs.
    """
    c_a = compute_path_confidence(scores_a)
    c_b = compute_path_confidence(scores_b)
    tau = max(float(temperature), 1e-4)
    # Numerically stable 2-class softmax
    diff = (c_a - c_b) / tau
    diff = max(-20.0, min(20.0, diff))
    w_a = 1.0 / (1.0 + math.exp(-diff))
    w_a = float(min(max_weight, max(min_weight, w_a)))
    w_b = 1.0 - w_a

    fused = (2.0 * w_a) / (k + ranks_a.astype(np.float64)) + (2.0 * w_b) / (
        k + ranks_b.astype(np.float64)
    )
    return fused, round(w_a, 4), round(w_b, 4)


@dataclass
class SearchResult:
    """Container for top-K search indices and scores."""

    indices: np.ndarray
    scores: np.ndarray


class VectorSearchIndex:
    """Unified vector search backend supporting FAISS IndexFlatIP and NumPy."""

    def __init__(self, embeddings: np.ndarray, backend: str = "faiss") -> None:
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.num_items, self.dim = self.embeddings.shape
        if backend == "faiss" and not HAS_FAISS:
            raise RuntimeError("FAISS backend requested but faiss-cpu is not installed.")
        if backend not in ("faiss", "numpy"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend = backend
        self._faiss_index = None
        if self.backend == "faiss":
            index = faiss.IndexFlatIP(self.dim)
            index.add(self.embeddings)
            self._faiss_index = index

    @classmethod
    def from_faiss_file(cls, faiss_path: str, embeddings: np.ndarray) -> "VectorSearchIndex":
        """Load a pre-built FAISS index from disk paired with the embeddings matrix."""
        if not HAS_FAISS:
            raise RuntimeError("faiss-cpu is not installed.")
        obj = cls.__new__(cls)
        obj.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        obj.num_items, obj.dim = obj.embeddings.shape
        obj.backend = "faiss"
        obj._faiss_index = faiss.read_index(str(faiss_path))
        return obj

    def save_faiss(self, path: str) -> None:
        """Persist the FAISS index to disk."""
        if self._faiss_index is None:
            raise RuntimeError("Index was not initialized with backend='faiss'.")
        faiss.write_index(self._faiss_index, str(path))

    def score_all(self, query: np.ndarray, exclude_idx: int | None = None) -> np.ndarray:
        """Return exact cosine similarity scores against all gallery items."""
        q = normalize_vec(query)
        scores = self.embeddings @ q
        if exclude_idx is not None and 0 <= exclude_idx < self.num_items:
            scores = scores.copy()
            scores[exclude_idx] = -np.inf
        return scores

    def search_topk(
        self,
        query: np.ndarray,
        top_k: int = 10,
        exclude_idx: int | None = None,
    ) -> SearchResult:
        """Fast top-K search using FAISS or NumPy argpartition."""
        q = normalize_vec(query)
        fetch_k = min(self.num_items, top_k + (1 if exclude_idx is not None else 0))

        if self.backend == "faiss" and self._faiss_index is not None:
            raw_scores, raw_indices = self._faiss_index.search(q.reshape(1, -1), fetch_k)
            indices = raw_indices[0]
            scores = raw_scores[0]
        else:
            all_scores = self.embeddings @ q
            if fetch_k < self.num_items:
                part = np.argpartition(-all_scores, fetch_k - 1)[:fetch_k]
                order = part[np.argsort(-all_scores[part], kind="mergesort")]
            else:
                order = np.argsort(-all_scores, kind="mergesort")
            indices = order.astype(np.int64)
            scores = all_scores[indices].astype(np.float32)

        if exclude_idx is not None:
            mask = indices != exclude_idx
            indices = indices[mask][:top_k]
            scores = scores[mask][:top_k]
        else:
            indices = indices[:top_k]
            scores = scores[:top_k]

        return SearchResult(indices=indices, scores=scores)


def dual_path_search_topk(
    index: VectorSearchIndex,
    q_a: np.ndarray,
    q_b: np.ndarray,
    top_k: int = 10,
    candidate_pool: int = 500,
    exclude_idx: int | None = None,
    fusion: str = "adaptive_rrf",
    rrf_k: int = 60,
    temperature: float = 0.75,
) -> dict[str, object]:
    """Production-fast dual-path top-K retrieval using FAISS candidate pooling.

    Retrieves top-`candidate_pool` candidates from each path via `index.search_topk`,
    fuses them via Static or Adaptive RRF, and returns explainability metadata.
    """
    pool_k = min(index.num_items, max(candidate_pool, top_k * 5))
    res_a = index.search_topk(q_a, top_k=pool_k, exclude_idx=exclude_idx)
    res_b = index.search_topk(q_b, top_k=pool_k, exclude_idx=exclude_idx)

    rank_map_a = {int(idx): r for r, idx in enumerate(res_a.indices, start=1)}
    rank_map_b = {int(idx): r for r, idx in enumerate(res_b.indices, start=1)}
    union_ids = list(dict.fromkeys([int(i) for i in res_a.indices] + [int(i) for i in res_b.indices]))

    default_rank = pool_k + 1
    r_a = np.array([rank_map_a.get(i, default_rank) for i in union_ids], dtype=np.int32)
    r_b = np.array([rank_map_b.get(i, default_rank) for i in union_ids], dtype=np.int32)

    if fusion == "adaptive_rrf":
        fused, w_a, w_b = adaptive_rrf(
            res_a.scores, res_b.scores, r_a, r_b, k=rrf_k, temperature=temperature
        )
    elif fusion == "static_rrf":
        fused = static_rrf(r_a, r_b, k=rrf_k)
        w_a, w_b = 0.5, 0.5
    else:
        raise ValueError(f"Unknown fusion mode: {fusion}")

    order = np.argsort(-fused, kind="mergesort")[:top_k]
    top_items = []
    for final_rank, pos in enumerate(order, start=1):
        g_idx = union_ids[int(pos)]
        top_items.append(
            {
                "gallery_idx": g_idx,
                "final_rank": final_rank,
                "fused_score": float(fused[pos]),
                "rank_a": rank_map_a.get(g_idx),
                "rank_b": rank_map_b.get(g_idx),
            }
        )

    return {
        "top_items": top_items,
        "top_a": [int(i) for i in res_a.indices[:top_k]],
        "top_b": [int(i) for i in res_b.indices[:top_k]],
        "weight_a": w_a,
        "weight_b": w_b,
        "conf_a": round(compute_path_confidence(res_a.scores), 4),
        "conf_b": round(compute_path_confidence(res_b.scores), 4),
    }


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and percentile bootstrap confidence interval (mean, low, high)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return mean_val, low, high


def summarize_ranks(
    ranks: list[int] | np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10, 50),
    n_bootstrap: int = 1000,
) -> dict[str, float]:
    """Compute Recall@K (%), MRR, Median Rank, and 95% bootstrap CI half-widths."""
    arr = np.asarray(ranks, dtype=np.float64)
    out: dict[str, float] = {}
    for k in ks:
        hits = (arr <= k).astype(np.float64) * 100.0
        mean_v, lo, hi = bootstrap_ci(hits, n_resamples=n_bootstrap)
        out[f"R@{k}"] = round(mean_v, 2)
        out[f"R@{k}_ci95"] = round((hi - lo) / 2.0, 2)

    rr = 1.0 / arr
    mrr_m, mrr_lo, mrr_hi = bootstrap_ci(rr, n_resamples=n_bootstrap)
    out["MRR"] = round(mrr_m, 4)
    out["MRR_ci95"] = round((mrr_hi - mrr_lo) / 2.0, 4)
    out["Mean Rank"] = round(float(np.mean(arr)), 2)
    out["Median Rank"] = round(float(np.median(arr)), 2)
    return out
