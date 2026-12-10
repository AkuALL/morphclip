"""Multi-Domain Composed Visual Search Engine (Streamlit App).

Presents a clean black-box visual search experience by default in the **Results** tab,
while separating weights, captions, rank breakdowns, and interpretations into **Details & Interpretation**.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from caption_editor import DEFAULT_GEMINI_MODEL, GeminiCaptionEditor  # noqa: E402
from retrieval_engine import (  # noqa: E402
    HAS_FAISS,
    VectorSearchIndex,
    compose_delta,
    dual_path_search_topk,
    normalize_vec,
)

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

_MODEL_NAME = "ViT-B-32"
_PRETRAINED_TAG = "laion2b_s34b_b79k"
_DEFAULT_LAMBDA = 1.0
_RRF_K = 60

FASHION_SAMPLES = [
    {
        "label": "Yellow Graphic T-Shirt",
        "image_id": "B002AH1PSC",
        "default_prompt": "Make it a black t-shirt with a green and white logo",
    },
    {
        "label": "Red Striped Dress Shirt with Tie",
        "image_id": "B008K644U8",
        "default_prompt": "Change to a green, black, and grey plaid shirt with a navy tie",
    },
    {
        "label": "Peach Palm Tree Hawaiian Shirt",
        "image_id": "B00EFZ786K",
        "default_prompt": "Make it blue with white palm trees",
    },
    {
        "label": "Black Short-Sleeve Work Shirt",
        "image_id": "B006SHCSEU",
        "default_prompt": "Make it a casual blue t-shirt with a logo",
    },
    {
        "label": "Blue Long-Sleeve Henley",
        "image_id": "B007Y2VXGW",
        "default_prompt": "Make it darker blue with short sleeves and no collar",
    },
]

CIRR_SAMPLES = [
    {
        "label": "Silverback Gorilla Standing",
        "image_id": "dev-327-3-img1",
        "default_prompt": "Make him sit with his mouth open looking to the right",
    },
    {
        "label": "Grey Shaggy Dog on Couch",
        "image_id": "dev-37-0-img0",
        "default_prompt": "Show the dog sitting in the snow instead of on top of a person on a couch.",
    },
    {
        "label": "Blue Jay on Autumn Leaves",
        "image_id": "dev-366-2-img0",
        "default_prompt": "Zoom out and have the bird facing the camera a little more.",
    },
    {
        "label": "Three Vintage Glass Bottles",
        "image_id": "dev-1028-1-img1",
        "default_prompt": "Increase the number of bottles to 10",
    },
    {
        "label": "Border Terrier Dog (White Background)",
        "image_id": "dev-274-3-img0",
        "default_prompt": "Tilt the dog's head.",
    },
    {
        "label": "Rainbow Lorikeet on Branch",
        "image_id": "dev-351-1-img1",
        "default_prompt": "Change the angle and add foliage in the background.",
    },
    {
        "label": "Dior Cologne Bottle & Box",
        "image_id": "dev-897-2-img0",
        "default_prompt": "Show the different shapes of containers lined up.",
    },
    {
        "label": "Husky Sled Team in Snow",
        "image_id": "dev-537-2-img0",
        "default_prompt": "Add mountains in the background and change the number of dogs to nine",
    },
]

st.set_page_config(
    page_title="Composed Visual Search",
    page_icon="🔍",
    layout="wide",
)


def _available_catalogs() -> dict[str, dict[str, object]]:
    """Detect which precomputed galleries are ready on disk."""
    catalogs: dict[str, dict[str, object]] = {}
    cirr_idx = ARTIFACTS_DIR / "cirr_50k_index.csv"
    cirr_emb = ARTIFACTS_DIR / "cirr_50k_vit_b_32_embeddings.npy"
    cirr_faiss = ARTIFACTS_DIR / "cirr_50k_vit_b_32.faiss"
    if cirr_idx.is_file() and cirr_emb.is_file():
        catalogs["Real-Life Objects (50K CIRR + COCO)"] = {
            "key": "cirr_50k",
            "domain": "real_life",
            "index_csv": cirr_idx,
            "emb_npy": cirr_emb,
            "faiss_path": cirr_faiss if cirr_faiss.is_file() else None,
            "cache_path": ARTIFACTS_DIR / "caption_cache_cirr.json",
        }

    fiq_idx = ARTIFACTS_DIR / "gallery_index.csv"
    fiq_emb = ARTIFACTS_DIR / "gallery_embeddings.npy"
    fiq_faiss = ARTIFACTS_DIR / "fashioniq_shirt_vit_b_32.faiss"
    if fiq_idx.is_file() and fiq_emb.is_file():
        catalogs["Fashion Shirts (6.3K FashionIQ)"] = {
            "key": "fashioniq_shirt",
            "domain": "fashion",
            "index_csv": fiq_idx,
            "emb_npy": fiq_emb,
            "faiss_path": fiq_faiss if fiq_faiss.is_file() else None,
            "cache_path": ARTIFACTS_DIR / "caption_cache_fashion.json",
        }
    return catalogs


@st.cache_resource(show_spinner="Preparing visual search engine...")
def _load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        _MODEL_NAME, pretrained=_PRETRAINED_TAG, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(_MODEL_NAME)
    with torch.no_grad():
        _ = model.encode_image(torch.zeros((1, 3, 224, 224), device=device))
        _ = model.encode_text(tokenizer(["a photo"]).to(device))
    return model, preprocess, tokenizer, device


@st.cache_resource(show_spinner="Loading catalog...")
def _load_catalog(
    index_csv_str: str,
    emb_npy_str: str,
    faiss_path_str: str | None,
) -> tuple[pd.DataFrame, VectorSearchIndex]:
    catalog_df = pd.read_csv(index_csv_str)
    embeddings = np.load(emb_npy_str).astype(np.float32)
    if faiss_path_str and HAS_FAISS and Path(faiss_path_str).is_file():
        vidx = VectorSearchIndex.from_faiss_file(faiss_path_str, embeddings)
    else:
        backend = "faiss" if HAS_FAISS else "numpy"
        vidx = VectorSearchIndex(embeddings, backend=backend)
    return catalog_df, vidx


def _interpret_weights(w_a: float, w_b: float, conf_a: float, conf_b: float) -> str:
    """Return a concise plain-English explanation of the adaptive fusion decision."""
    diff = w_a - w_b
    if abs(diff) < 0.05:
        return (
            f"Both paths showed similar top-candidate separation (conf_A={conf_a:.2f} vs "
            f"conf_B={conf_b:.2f}), so adaptive fusion weighted them almost equally "
            f"({w_a:.2f} / {w_b:.2f})."
        )
    if diff > 0:
        return (
            f"Adaptive fusion leaned toward **Path A (Auto Edited Caption)** ({w_a:.2f} vs {w_b:.2f}) "
            f"because its top candidates stood out more sharply from the background "
            f"(conf_A={conf_a:.2f} > conf_B={conf_b:.2f})."
        )
    return (
        f"Adaptive fusion leaned toward **Path B (Delta-Composed Visual+Edit)** ({w_b:.2f} vs {w_a:.2f}) "
        f"because visually anchored candidates formed a sharper peak "
        f"(conf_B={conf_b:.2f} > conf_A={conf_a:.2f})."
    )


def _run_search(
    ref_pil: Image.Image,
    ref_caption: str,
    edited_caption: str,
    exclude_idx: int | None,
    top_k: int,
    model,
    preprocess,
    tokenizer,
    device: str,
    vidx: VectorSearchIndex,
) -> tuple[dict[str, object], dict[str, float]]:
    """Encode query vectors with CLIP and run dual-path retrieval with adaptive RRF."""
    t0 = time.perf_counter()
    with torch.no_grad():
        img_t = preprocess(ref_pil.convert("RGB")).unsqueeze(0).to(device)
        v_r = model.encode_image(img_t).float()
        v_r = (v_r / v_r.norm(dim=-1, keepdim=True))[0].cpu().numpy().astype(np.float32)

        texts = [edited_caption, ref_caption]
        toks = tokenizer(texts).to(device)
        t_feats = model.encode_text(toks).float()
        t_feats = (t_feats / t_feats.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    if device == "cuda":
        torch.cuda.synchronize()
    clip_ms = (time.perf_counter() - t0) * 1000.0

    q_a = normalize_vec(t_feats[0])
    q_b = compose_delta(v_r, t_feats[1], t_feats[0], lam=_DEFAULT_LAMBDA)

    t1 = time.perf_counter()
    result = dual_path_search_topk(
        index=vidx,
        q_a=q_a,
        q_b=q_b,
        top_k=top_k,
        candidate_pool=500,
        exclude_idx=exclude_idx,
        fusion="adaptive_rrf",
        rrf_k=_RRF_K,
    )
    search_ms = (time.perf_counter() - t1) * 1000.0
    return result, {"clip_ms": round(clip_ms, 2), "search_ms": round(search_ms, 2)}


def main() -> None:
    catalogs = _available_catalogs()
    if not catalogs:
        st.error("No gallery artifacts found in `artifacts/`. Run `src/extract_gallery.py` first.")
        return

    model, preprocess, tokenizer, device = _load_clip()

    with st.sidebar:
        st.header("Search Settings")
        chosen_catalog_name = st.selectbox("Image Catalog", options=list(catalogs.keys()), index=0)
        cat_cfg = catalogs[chosen_catalog_name]
        top_k = st.radio("Number of results", options=[5, 10, 15], index=1, horizontal=True)

        with st.expander("API Settings", expanded=False):
            manual_key = st.text_input(
                "GEMINI_API_KEY (optional override)",
                type="password",
                help="Reads from .env automatically if configured.",
            )

        st.divider()
        st.subheader("How it works")
        st.markdown(
            "1. **Choose or upload** a reference photo.\n"
            "2. **Describe the change** you want to apply.\n"
            "3. **Browse matching results** across the catalog."
        )

    catalog_df, vidx = _load_catalog(
        str(cat_cfg["index_csv"]),
        str(cat_cfg["emb_npy"]),
        str(cat_cfg["faiss_path"]) if cat_cfg["faiss_path"] else None,
    )
    editor = GeminiCaptionEditor(
        cache_path=cat_cfg["cache_path"],
        model_name=DEFAULT_GEMINI_MODEL,
        api_key=manual_key.strip() or None,
    )

    id_to_idx = dict(zip(catalog_df["image_id"], catalog_df["gallery_idx"]))
    idx_to_id = dict(zip(catalog_df["gallery_idx"], catalog_df["image_id"]))
    idx_to_path = {
        int(row["gallery_idx"]): PROJECT_ROOT / row["image_path"]
        for _, row in catalog_df.iterrows()
    }

    st.title("Composed Visual Search")
    st.markdown(
        f"Start with a reference photo, describe what you'd like to change, and discover matching images across **{len(catalog_df):,}** items."
    )

    col_left, col_right = st.columns([1.0, 1.8], gap="large")
    ref_pil: Image.Image | None = None
    ref_id_str: str | None = None
    exclude_idx: int | None = None
    selected_sample: dict[str, str] | None = None

    raw_samples = CIRR_SAMPLES if cat_cfg["key"] == "cirr_50k" else FASHION_SAMPLES
    samples = [s for s in raw_samples if s["image_id"] in id_to_idx]

    with col_left:
        st.subheader("1. Reference Image")
        mode_opts = ["Try a Sample Image", "Upload Your Own Image"] if samples else ["Upload Your Own Image"]
        input_mode = st.radio("Source", options=mode_opts, horizontal=True, label_visibility="collapsed")
        if input_mode == "Try a Sample Image" and samples:
            labels = [s["label"] for s in samples]
            chosen_label = st.selectbox("Choose a sample", options=labels, index=0)
            selected_sample = next(s for s in samples if s["label"] == chosen_label)
            ref_id_str = selected_sample["image_id"]
            exclude_idx = int(id_to_idx[ref_id_str])
            with Image.open(idx_to_path[exclude_idx]) as im:
                ref_pil = im.convert("RGB")
            st.image(ref_pil, caption=f"Reference ({ref_id_str})", width=280)
        else:
            uploaded = st.file_uploader("Upload an image (PNG or JPG)", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                ref_pil = Image.open(uploaded).convert("RGB")
                st.image(ref_pil, caption="Uploaded Reference", width=280)
            else:
                st.info("Upload any photo to start searching.")

    with col_right:
        st.subheader("2. Desired Change")
        default_text = (
            selected_sample["default_prompt"]
            if selected_sample is not None
            else (
                "Change the setting to a sunny beach with two dogs"
                if cat_cfg["domain"] == "real_life"
                else "Make it navy blue with short sleeves"
            )
        )
        user_prompt = st.text_input(
            "Describe what you'd like to change",
            value=default_text,
            key=f"prompt_{cat_cfg['key']}_{ref_id_str or 'upload'}",
        )
        if not editor.has_api_key:
            st.caption(
                "Offline fallback active for uncached uploads (configure `GEMINI_API_KEY` in `.env` or API Settings for live visual editing)."
            )
        search_clicked = st.button("Search Catalog", type="primary")

    st.divider()

    should_run = ref_pil is not None and bool(user_prompt.strip()) and (
        search_clicked or selected_sample is not None or input_mode == "Upload Your Own Image"
    )
    if not should_run or ref_pil is None:
        return

    t_cap0 = time.perf_counter()
    with st.spinner("Searching catalog..."):
        cap_out = editor.generate_or_fallback(
            image=ref_pil,
            modification_text=user_prompt.strip(),
            domain=str(cat_cfg["domain"]),
            image_id=ref_id_str,
        )
        cap_ms = round((time.perf_counter() - t_cap0) * 1000.0, 1)

        search_out, timings = _run_search(
            ref_pil=ref_pil,
            ref_caption=cap_out["reference_caption"],
            edited_caption=cap_out["edited_caption"],
            exclude_idx=exclude_idx,
            top_k=top_k,
            model=model,
            preprocess=preprocess,
            tokenizer=tokenizer,
            device=device,
            vidx=vidx,
        )

    top_items: list[dict[str, object]] = search_out["top_items"]
    tab_results, tab_details = st.tabs(["Results", "Details & Interpretation"])

    with tab_results:
        st.subheader(f"Top {len(top_items)} Matching Results")
        for row_start in range(0, len(top_items), 5):
            chunk = top_items[row_start : row_start + 5]
            cols = st.columns(5)
            for offset, item in enumerate(chunk):
                g_idx = int(item["gallery_idx"])
                with cols[offset]:
                    with Image.open(idx_to_path[g_idx]) as im:
                        st.image(im.convert("RGB"), use_container_width=True)
                    st.caption(f"Result #{item['final_rank']}")

    with tab_details:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Path A Weight (w_A)", f"{search_out['weight_a']:.2f}", f"conf {search_out['conf_a']:.2f}")
        m2.metric("Path B Weight (w_B)", f"{search_out['weight_b']:.2f}", f"conf {search_out['conf_b']:.2f}")
        m3.metric(
            "CLIP + Search Latency",
            f"{timings['clip_ms'] + timings['search_ms']:.1f} ms",
            f"{vidx.backend.upper()} {timings['search_ms']:.2f} ms",
        )
        m4.metric("Caption Source", cap_out["source"].upper(), f"{cap_ms:.0f} ms")

        st.info(
            _interpret_weights(
                float(search_out["weight_a"]),
                float(search_out["weight_b"]),
                float(search_out["conf_a"]),
                float(search_out["conf_b"]),
            )
        )

        c1, c2 = st.columns(2)
        c1.markdown(f"**Auto Reference Caption:** `{cap_out['reference_caption']}`")
        c2.markdown(f"**Auto Edited Caption (Path A):** `{cap_out['edited_caption']}`")

        st.subheader("Per-Result Rank Breakdown")
        breakdown_rows = []
        for item in top_items:
            g_idx = int(item["gallery_idx"])
            breakdown_rows.append(
                {
                    "Final Rank": int(item["final_rank"]),
                    "Image ID": str(idx_to_id.get(g_idx, g_idx)),
                    "Path A Rank": f"#{item['rank_a']}" if item["rank_a"] is not None else ">500",
                    "Path B Rank": f"#{item['rank_b']}" if item["rank_b"] is not None else ">500",
                    "Fused RRF Score": round(float(item["fused_score"]), 5),
                }
            )
        st.dataframe(pd.DataFrame(breakdown_rows), use_container_width=True, hide_index=True)

        st.subheader("Single-Path Comparison (Top-5)")
        col_path_a, col_path_b = st.columns(2, gap="large")
        with col_path_a:
            st.markdown("**Path A Only: Auto Edited Caption**")
            cols_a = st.columns(5)
            for i, g_idx in enumerate(search_out["top_a"][:5], start=1):
                with cols_a[i - 1]:
                    with Image.open(idx_to_path[int(g_idx)]) as im:
                        st.image(im.convert("RGB"), use_container_width=True)
                    st.caption(f"A #{i}")
        with col_path_b:
            st.markdown("**Path B Only: Delta-Text Composition**")
            cols_b = st.columns(5)
            for i, g_idx in enumerate(search_out["top_b"][:5], start=1):
                with cols_b[i - 1]:
                    with Image.open(idx_to_path[int(g_idx)]) as im:
                        st.image(im.convert("RGB"), use_container_width=True)
                    st.caption(f"B #{i}")


if __name__ == "__main__":
    main()
