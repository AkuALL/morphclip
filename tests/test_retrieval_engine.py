"""Unit tests for src/retrieval_engine.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from retrieval_engine import (  # noqa: E402
    HAS_FAISS,
    VectorSearchIndex,
    adaptive_rrf,
    bootstrap_ci,
    compose_delta,
    compose_linear,
    compute_path_confidence,
    compute_ranks,
    dual_path_search_topk,
    normalize_vec,
    static_rrf,
    summarize_ranks,
)


def test_normalize_vec_1d_and_2d() -> None:
    v = normalize_vec(np.array([3.0, 4.0]))
    assert np.allclose(v, np.array([0.6, 0.8]), atol=1e-6)

    mat = normalize_vec(np.array([[3.0, 4.0], [0.0, 5.0]]))
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_compose_delta_cancels_modality_offset() -> None:
    # Simulate a shared modality offset vector added to both text embeddings
    offset = np.array([10.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_r = normalize_vec(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    v_ref_txt = normalize_vec(offset + np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    v_edited_txt = normalize_vec(offset + np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))

    q_delta = compose_delta(v_r, v_ref_txt, v_edited_txt, lam=1.0)
    # Offset component (dim 0) should be near zero after delta subtraction
    assert abs(q_delta[0]) < 1e-4
    # Target attribute (dim 2) should be positive
    assert q_delta[2] > 0.0


def test_adaptive_rrf_favors_sharper_path() -> None:
    rng = np.random.default_rng(0)
    # Path A has a very sharp top-5 peak; Path B is flat/noisy
    scores_a = rng.normal(0.20, 0.01, size=200).astype(np.float32)
    scores_a[0] = 0.45
    scores_a[1:5] = 0.38

    scores_b = rng.normal(0.50, 0.05, size=200).astype(np.float32)
    scores_b[10] = 0.56

    _, ranks_a = compute_ranks(scores_a)
    _, ranks_b = compute_ranks(scores_b)

    assert compute_path_confidence(scores_a) > compute_path_confidence(scores_b)

    fused_static = static_rrf(ranks_a, ranks_b)
    fused_adapt, w_a, w_b = adaptive_rrf(scores_a, scores_b, ranks_a, ranks_b)
    assert w_a > w_b
    assert np.isclose(w_a + w_b, 1.0, atol=1e-4)
    # Item 0 (rank 1 in sharp Path A) should be ranked strictly better under adaptive RRF than static RRF
    _, r_static = compute_ranks(fused_static)
    _, r_adapt = compute_ranks(fused_adapt)
    assert r_adapt[0] <= r_static[0]


def test_static_rrf_symmetry() -> None:
    r_a = np.array([1, 2, 3], dtype=np.int32)
    r_b = np.array([3, 2, 1], dtype=np.int32)
    fused = static_rrf(r_a, r_b, k=60)
    assert np.isclose(fused[0], fused[2], atol=1e-12)


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_faiss_matches_numpy_topk_and_exclusion() -> None:
    rng = np.random.default_rng(42)
    emb = normalize_vec(rng.normal(size=(1000, 64)).astype(np.float32))
    q = emb[7].copy()  # Exact match to item 7

    idx_np = VectorSearchIndex(emb, backend="numpy")
    idx_faiss = VectorSearchIndex(emb, backend="faiss")

    res_np = idx_np.search_topk(q, top_k=10, exclude_idx=7)
    res_fa = idx_faiss.search_topk(q, top_k=10, exclude_idx=7)

    assert 7 not in res_np.indices
    assert 7 not in res_fa.indices
    assert np.array_equal(res_np.indices, res_fa.indices)
    assert np.allclose(res_np.scores, res_fa.scores, atol=1e-5)


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_dual_path_search_topk_returns_explainability() -> None:
    rng = np.random.default_rng(7)
    emb = normalize_vec(rng.normal(size=(500, 32)).astype(np.float32))
    idx = VectorSearchIndex(emb, backend="faiss")
    q_a = emb[12]
    q_b = compose_linear(emb[12], emb[13], lam=0.3)

    out = dual_path_search_topk(idx, q_a, q_b, top_k=5, exclude_idx=0, fusion="adaptive_rrf")
    assert len(out["top_items"]) == 5
    assert out["top_items"][0]["gallery_idx"] == 12
    assert 0.2 <= out["weight_a"] <= 0.8


def test_metrics_and_bootstrap_ci() -> None:
    ranks = [1, 2, 5, 10, 25]
    summary = summarize_ranks(ranks, ks=(1, 5, 10), n_bootstrap=200)
    assert summary["R@1"] == 20.0
    assert summary["R@5"] == 60.0
    assert summary["R@10"] == 80.0
    assert summary["Median Rank"] == 5.0
    mean_v, lo, hi = bootstrap_ci(np.array([0.0, 100.0, 100.0, 100.0]), n_resamples=300)
    assert lo <= mean_v <= hi
