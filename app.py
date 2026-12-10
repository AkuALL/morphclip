"""MorphCLIP — Composed Visual Search (Streamlit App).

Quiet light-table UI with a black-box Results contact sheet and a separate Details tab.
"""

from __future__ import annotations

import base64
import gc
import html
import io
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from asset_store import (  # noqa: E402
    CURATED_SAMPLES,
    ThumbnailStore,
    resolve_catalog_assets,
)
from caption_editor import DEFAULT_GEMINI_MODEL, GeminiCaptionEditor  # noqa: E402
from retrieval_engine import (  # noqa: E402
    HAS_FAISS,
    VectorSearchIndex,
    compose_delta,
    dual_path_search_topk,
    normalize_vec,
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEPLOY_ASSETS_DIR = PROJECT_ROOT / "deploy_assets"
DEFAULT_ASSETS_REPO = "Alrivaldi/morphclip-assets"

_MODEL_NAME = "ViT-B-32"
_PRETRAINED_TAG = "laion2b_s34b_b79k"
_DEFAULT_LAMBDA = 1.0
_RRF_K = 60

st.set_page_config(
    page_title="MorphCLIP",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --bg: #fafafa;
    --surface: #ffffff;
    --raised: #f4f4f5;
    --ink: #171717;
    --ink-2: #525252;
    --ink-3: #737373;
    --hairline: rgba(23, 23, 23, 0.08);
    --hairline-strong: rgba(23, 23, 23, 0.16);
    --accent: #1d4ed8;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg);
    color: var(--ink);
}

/* Hide noisy Streamlit chrome while preserving sidebar toggle */
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stAppDeployButton"], .stAppDeployButton, [data-testid="stBaseButton-header"] { display: none !important; }
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.5rem;
}

.block-container {
    max-width: 1360px;
    padding: 24px 32px 48px 32px !important;
}

/* Sidebar: compact 256px graphite surface */
section[data-testid="stSidebar"] {
    width: 256px !important;
    background-color: var(--raised);
    border-right: 1px solid var(--hairline);
}
section[data-testid="stSidebar"] > div:first-child {
    padding: 20px 16px;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
    font-size: 13px !important;
    color: var(--ink-2);
}

/* Top bar */
.mc-topbar {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 16px;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--hairline);
}
.mc-wordmark {
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--ink);
    line-height: 1;
}
.mc-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    color: var(--ink-3);
}

/* Form controls */
.stTextInput input, .stSelectbox > div > div {
    background-color: var(--surface) !important;
    border: 1px solid var(--hairline-strong) !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    color: var(--ink) !important;
    transition: border-color 140ms var(--ease);
}
.stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.12) !important;
}
.stButton > button[kind="primary"] {
    background-color: var(--ink) !important;
    color: #ffffff !important;
    border: 1px solid var(--ink) !important;
    border-radius: 8px !important;
    height: 40px !important;
    padding: 0 20px !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    transition: background-color 140ms var(--ease), transform 120ms var(--ease);
}
.stButton > button[kind="primary"]:hover {
    background-color: #2e2e2e !important;
}
.stButton > button[kind="primary"]:active {
    transform: scale(0.985);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
    border-bottom: 1px solid var(--hairline);
    margin-top: 20px;
    margin-bottom: 20px;
}
.stTabs [data-baseweb="tab"] {
    height: 36px;
    padding: 0 2px 8px 2px;
    font-size: 14px;
    font-weight: 500;
    color: var(--ink-3);
    background: transparent !important;
    border-bottom: 2px solid transparent;
    transition: color 140ms var(--ease);
}
.stTabs [aria-selected="true"] {
    color: var(--ink) !important;
    border-bottom: 2px solid var(--accent) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
}

/* Reference frame */
.mc-ref-frame {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 8px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}
.mc-ref-frame img {
    width: 100%;
    aspect-ratio: 4 / 3;
    object-fit: cover;
    border-radius: 4px;
    display: block;
}
.mc-ref-empty {
    aspect-ratio: 4 / 3;
    border: 1px dashed var(--hairline-strong);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--ink-3);
    font-size: 13px;
    background: var(--surface);
}

/* Contact sheet grid (Moment 1) */
.mc-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 16px;
}
.mc-grid-compact {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
}
.mc-frame {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 8px;
    transition: border-color 140ms var(--ease);
}
.mc-frame:hover {
    border-color: var(--hairline-strong);
}
.mc-frame img {
    width: 100%;
    aspect-ratio: 4 / 3;
    object-fit: cover;
    border-radius: 4px;
    display: block;
    background: var(--raised);
}
.mc-idx {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    color: var(--ink-3);
    margin-top: 8px;
    line-height: 16px;
}

/* Details tab stats & balance bar (Moment 2) */
.mc-stats {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 20px;
}
.mc-stat {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 16px;
}
.mc-stat-label {
    font-size: 12px;
    color: var(--ink-3);
    line-height: 16px;
    margin-bottom: 8px;
}
.mc-stat-val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 24px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    line-height: 1.1;
}
.mc-stat-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    color: var(--ink-2);
    margin-top: 6px;
}
.mc-balance-card {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 20px;
}
.mc-balance-head {
    display: flex;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    color: var(--ink-2);
    margin-bottom: 8px;
}
.mc-balance-track {
    width: 100%;
    height: 6px;
    border-radius: 4px;
    background: #d4d4d8;
    overflow: hidden;
    display: flex;
}
.mc-balance-a {
    background: var(--accent);
    height: 100%;
}
.mc-balance-note {
    font-size: 13px;
    color: var(--ink-2);
    line-height: 20px;
    margin-top: 12px;
}
.mc-captions {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 24px;
}
.mc-cap-card {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 16px;
}
.mc-cap-label {
    font-size: 12px;
    color: var(--ink-3);
    margin-bottom: 6px;
}
.mc-cap-text {
    font-size: 14px;
    color: var(--ink);
    line-height: 20px;
}
.mc-sec-title {
    font-size: 14px;
    font-weight: 500;
    color: var(--ink);
    margin: 24px 0 12px 0;
}
.mc-path-label {
    font-size: 12px;
    color: var(--ink-2);
    margin-bottom: 8px;
}

@media (max-width: 960px) {
    .mc-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .mc-stats, .mc-captions { grid-template-columns: 1fr; }
}
</style>
"""


def _get_assets_repo() -> str | None:
    repo = os.getenv("MORPHCLIP_ASSETS_REPO", "").strip()
    if repo:
        return repo
    try:
        secret_repo = st.secrets.get("MORPHCLIP_ASSETS_REPO", "")
        cleaned = str(secret_repo).strip()
        if cleaned:
            return cleaned
    except Exception:
        pass
    return DEFAULT_ASSETS_REPO


def _get_secret_gemini_key() -> str | None:
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        return str(key).strip() or None
    except Exception:
        return None


def _available_sources(assets_repo: str | None) -> list[dict[str, object]]:
    """Detect all precomputed OpenCLIP ViT-B/32 galleries on disk or HF Hub."""
    sources: list[dict[str, object]] = []
    cirr_idx = ARTIFACTS_DIR / "cirr_50k_index.csv"
    cirr_emb = ARTIFACTS_DIR / "cirr_50k_vit_b_32_embeddings.npy"
    if cirr_idx.is_file() and (cirr_emb.is_file() or bool(assets_repo)):
        sources.append(
            {
                "key": "cirr_50k",
                "tag": "CIRR + COCO",
                "index_csv": cirr_idx,
                "emb_npy": cirr_emb,
                "thumbs_candidates": (
                    str(ARTIFACTS_DIR / "cirr_50k_thumbs.sqlite"),
                    str(DEPLOY_ASSETS_DIR / "cirr_50k_thumbs.sqlite"),
                ),
            }
        )

    fiq_idx = ARTIFACTS_DIR / "gallery_index.csv"
    fiq_emb = ARTIFACTS_DIR / "gallery_embeddings.npy"
    if fiq_idx.is_file() and (fiq_emb.is_file() or bool(assets_repo)):
        sources.append(
            {
                "key": "fashioniq_shirt",
                "tag": "FashionIQ",
                "index_csv": fiq_idx,
                "emb_npy": fiq_emb,
                "thumbs_candidates": (
                    str(ARTIFACTS_DIR / "fashioniq_thumbs.sqlite"),
                    str(DEPLOY_ASSETS_DIR / "fashioniq_thumbs.sqlite"),
                ),
            }
        )
    return sources


@st.cache_resource(show_spinner="Loading model")
def _load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(2, os.cpu_count() or 2))
    model, _, preprocess = open_clip.create_model_and_transforms(
        _MODEL_NAME, pretrained=_PRETRAINED_TAG, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(_MODEL_NAME)
    with torch.no_grad():
        _ = model.encode_image(torch.zeros((1, 3, 224, 224), device=device))
        _ = model.encode_text(tokenizer(["a photo"]).to(device))
    gc.collect()
    return model, preprocess, tokenizer, device


@st.cache_resource(show_spinner="Loading catalog (downloading assets on first launch)")
def _load_unified_catalog(
    source_specs: tuple[tuple[str, str, str, tuple[str, ...]], ...],
    assets_repo: str | None,
) -> tuple[int, dict[str, int], dict[int, str], VectorSearchIndex, ThumbnailStore]:
    resolved_sources: list[tuple[pd.DataFrame, Path, tuple[int, int]]] = []
    sqlite_slices: list[tuple[int, int, Path]] = []
    total_rows = 0
    dim = 0

    for key, index_csv_str, emb_npy_str, thumbs_candidates in source_specs:
        df = pd.read_csv(index_csv_str, usecols=["image_id", "image_path"])
        first_rel = str(df.iloc[0]["image_path"]) if not df.empty else ""
        sample_local = (PROJECT_ROOT / first_rel) if first_rel else None

        resolved_emb, resolved_thumbs = resolve_catalog_assets(
            catalog_key=key,
            emb_local=Path(emb_npy_str),
            thumbs_local_candidates=[Path(p) for p in thumbs_candidates],
            sample_image_local=sample_local,
            assets_repo=assets_repo,
        )
        emb_shape = np.load(resolved_emb, mmap_mode="r").shape
        n_rows, emb_dim = int(emb_shape[0]), int(emb_shape[1])
        if len(df) != n_rows:
            raise ValueError(f"Index/embedding row mismatch for {key}: {len(df)} vs {n_rows}")
        if dim == 0:
            dim = emb_dim
        elif dim != emb_dim:
            raise ValueError(f"Embedding dim mismatch for {key}: {emb_dim} vs {dim}")

        if resolved_thumbs is not None:
            sqlite_slices.append((total_rows, total_rows + n_rows, resolved_thumbs))
        resolved_sources.append((df, resolved_emb, (total_rows, total_rows + n_rows)))
        total_rows += n_rows

    unified_emb = np.empty((total_rows, dim), dtype=np.float32)
    all_ids: list[str] = []
    all_paths: list[str] = []
    for df, resolved_emb, (start, end) in resolved_sources:
        emb_mmap = np.load(resolved_emb, mmap_mode="r")
        unified_emb[start:end] = emb_mmap
        del emb_mmap
        all_ids.extend(df["image_id"].astype(str).tolist())
        all_paths.extend(df["image_path"].astype(str).tolist())
    resolved_sources.clear()
    gc.collect()

    use_faiss = HAS_FAISS and (torch.cuda.is_available() or os.getenv("MORPHCLIP_USE_FAISS", "0") == "1")
    backend = "faiss" if use_faiss else "numpy"
    vidx = VectorSearchIndex(unified_emb, backend=backend)

    id_to_idx = dict(zip(all_ids, range(total_rows)))
    idx_to_id = dict(zip(range(total_rows), all_ids))
    idx_to_relpath = dict(zip(range(total_rows), all_paths))

    thumb_store = ThumbnailStore(
        project_root=PROJECT_ROOT,
        idx_to_relpath=idx_to_relpath,
        sqlite_slices=sqlite_slices,
    )
    return total_rows, id_to_idx, idx_to_id, vidx, thumb_store


@st.cache_data(show_spinner=False, max_entries=400)
def _get_thumb_b64(
    gallery_idx: int,
    compact: bool,
    _store: ThumbnailStore,
) -> str:
    """Return a cached JPEG data URI for a gallery item."""
    return _store.get_thumb_data_uri(gallery_idx, compact=compact)


def _thumb_b64_from_pil(im: Image.Image, size: tuple[int, int] = (480, 360)) -> str:
    cropped = ImageOps.fit(im.convert("RGB"), size, method=Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _interpret_weights(w_a: float, w_b: float, conf_a: float, conf_b: float) -> str:
    diff = w_a - w_b
    if abs(diff) < 0.05:
        return (
            f"Both paths produced similar top-candidate separation ({conf_a:.2f} vs {conf_b:.2f}), "
            f"contributing nearly equally to the final ranking."
        )
    if diff > 0:
        return (
            f"Weighted toward edited-caption search ({w_a * 100:.0f}%) because its top matches "
            f"separated more cleanly from the background ({conf_a:.2f} vs {conf_b:.2f})."
        )
    return (
        f"Weighted toward delta-composed visual search ({w_b * 100:.0f}%) because visually anchored "
        f"matches formed a sharper peak ({conf_b:.2f} vs {conf_a:.2f})."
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
    t0 = time.perf_counter()
    with torch.no_grad():
        img_t = preprocess(ref_pil.convert("RGB")).unsqueeze(0).to(device)
        v_r = model.encode_image(img_t).float()
        v_r = (v_r / v_r.norm(dim=-1, keepdim=True))[0].cpu().numpy().astype(np.float32)

        toks = tokenizer([edited_caption, ref_caption]).to(device)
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
    return result, {"clip_ms": round(clip_ms, 1), "search_ms": round(search_ms, 1)}


def _render_contact_sheet(
    gallery_indices: list[int],
    thumb_store: ThumbnailStore,
    compact: bool = False,
) -> str:
    grid_cls = "mc-grid-compact" if compact else "mc-grid"
    cards = []
    for rank, g_idx in enumerate(gallery_indices, start=1):
        src = _get_thumb_b64(int(g_idx), compact, thumb_store)
        cards.append(
            f'<div class="mc-frame">'
            f'<img src="{src}" alt="Frame {rank:02d}" loading="lazy" />'
            f'<div class="mc-idx">{rank:02d}</div>'
            f"</div>"
        )
    return f'<div class="{grid_cls}">{"".join(cards)}</div>'


def main() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)

    assets_repo = _get_assets_repo()
    sources = _available_sources(assets_repo)
    if not sources:
        st.error("No gallery artifacts found in artifacts/. Run src/extract_gallery.py first.")
        return

    model, preprocess, tokenizer, device = _load_clip()

    with st.sidebar:
        top_k = st.radio("Results", options=[5, 10, 15], index=1, horizontal=True)

        with st.expander("API key", expanded=False):
            manual_key = st.text_input(
                "Gemini API key",
                type="password",
                placeholder="Optional (uses server key by default)",
            )

    source_specs = tuple(
        (
            str(s["key"]),
            str(s["index_csv"]),
            str(s["emb_npy"]),
            tuple(str(p) for p in s["thumbs_candidates"]),
        )
        for s in sources
    )
    n_images, id_to_idx, idx_to_id, vidx, thumb_store = _load_unified_catalog(source_specs, assets_repo)
    tag_label = " + ".join(str(s["tag"]) for s in sources)

    st.markdown(
        f'<div class="mc-topbar">'
        f'<div class="mc-wordmark">MorphCLIP</div>'
        f'<div class="mc-meta">{n_images:,} images &middot; {html.escape(tag_label)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    samples = [s for s in CURATED_SAMPLES if s["image_id"] in id_to_idx]

    col_thumb, col_query = st.columns([0.9, 2.3], gap="large")
    ref_pil: Image.Image | None = None
    ref_id_str: str | None = None
    exclude_idx: int | None = None
    selected_sample: dict[str, str] | None = None

    with col_query:
        mode_opts = ["Sample", "Upload"] if samples else ["Upload"]
        input_mode = st.radio("Source", options=mode_opts, horizontal=True, label_visibility="collapsed")

        if input_mode == "Sample" and samples:
            labels = [s["label"] for s in samples]
            chosen_label = st.selectbox("Reference", options=labels, index=0)
            selected_sample = next(s for s in samples if s["label"] == chosen_label)
            ref_id_str = selected_sample["image_id"]
            exclude_idx = int(id_to_idx[ref_id_str])
            ref_pil = thumb_store.get_sample_pil(ref_id_str, exclude_idx)
        else:
            uploaded = st.file_uploader("Reference image", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                ref_pil = Image.open(uploaded).convert("RGB")

        default_text = (
            selected_sample["default_prompt"]
            if selected_sample is not None
            else "Change color or setting"
        )
        in_col, btn_col = st.columns([4.2, 1.0], gap="small", vertical_alignment="bottom")
        with in_col:
            user_prompt = st.text_input(
                "Edit",
                value=default_text,
                placeholder="Describe change",
                key=f"prompt_{ref_id_str or 'upload'}",
            )
        with btn_col:
            search_clicked = st.button("Search", type="primary", width="stretch")

    with col_thumb:
        if ref_pil is not None:
            ref_src = _thumb_b64_from_pil(ref_pil)
            st.markdown(
                f'<div class="mc-ref-frame"><img src="{ref_src}" alt="Reference" /></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="mc-ref-empty">No image selected</div>', unsafe_allow_html=True)

    should_run = ref_pil is not None and bool(user_prompt.strip()) and (
        search_clicked or selected_sample is not None or input_mode == "Upload"
    )
    if not should_run or ref_pil is None:
        return

    active_domain = selected_sample["domain"] if selected_sample is not None else "general"
    cache_file = (
        ARTIFACTS_DIR / "caption_cache_cirr.json"
        if active_domain == "real_life"
        else ARTIFACTS_DIR / "caption_cache_unified.json"
    )
    resolved_api_key = manual_key.strip() or _get_secret_gemini_key()
    editor = GeminiCaptionEditor(
        cache_path=cache_file,
        model_name=DEFAULT_GEMINI_MODEL,
        api_key=resolved_api_key,
    )

    t_cap0 = time.perf_counter()
    with st.spinner("Searching"):
        cap_out = editor.generate_or_fallback(
            image=ref_pil,
            modification_text=user_prompt.strip(),
            domain=active_domain,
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
    tab_results, tab_details = st.tabs(["Results", "Details"])

    with tab_results:
        st.markdown(
            _render_contact_sheet([int(item["gallery_idx"]) for item in top_items], thumb_store),
            unsafe_allow_html=True,
        )

    with tab_details:
        w_a = float(search_out["weight_a"])
        w_b = float(search_out["weight_b"])
        conf_a = float(search_out["conf_a"])
        conf_b = float(search_out["conf_b"])
        total_ms = timings["clip_ms"] + timings["search_ms"]
        src_label = cap_out["source"].capitalize()

        st.markdown(
            f'<div class="mc-stats">'
            f'<div class="mc-stat"><div class="mc-stat-label">Path A weight</div>'
            f'<div class="mc-stat-val">{w_a:.2f}</div>'
            f'<div class="mc-stat-sub">Confidence {conf_a:.2f}</div></div>'
            f'<div class="mc-stat"><div class="mc-stat-label">Path B weight</div>'
            f'<div class="mc-stat-val">{w_b:.2f}</div>'
            f'<div class="mc-stat-sub">Confidence {conf_b:.2f}</div></div>'
            f'<div class="mc-stat"><div class="mc-stat-label">Retrieval latency</div>'
            f'<div class="mc-stat-val">{total_ms:.1f} ms</div>'
            f'<div class="mc-stat-sub">{vidx.backend.upper()} {timings["search_ms"]:.1f} ms</div></div>'
            f'<div class="mc-stat"><div class="mc-stat-label">Caption source</div>'
            f'<div class="mc-stat-val">{html.escape(src_label)}</div>'
            f'<div class="mc-stat-sub">{cap_ms:.1f} ms</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        pct_a = round(w_a * 100.0, 1)
        pct_b = round(w_b * 100.0, 1)
        note = html.escape(_interpret_weights(w_a, w_b, conf_a, conf_b))
        st.markdown(
            f'<div class="mc-balance-card">'
            f'<div class="mc-balance-head">'
            f"<span>Path A &middot; Edited caption ({pct_a:.0f}%)</span>"
            f"<span>Path B &middot; Delta composition ({pct_b:.0f}%)</span>"
            f"</div>"
            f'<div class="mc-balance-track"><div class="mc-balance-a" style="width:{pct_a}%"></div></div>'
            f'<div class="mc-balance-note">{note}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="mc-captions">'
            f'<div class="mc-cap-card"><div class="mc-cap-label">Reference caption</div>'
            f'<div class="mc-cap-text">{html.escape(cap_out["reference_caption"])}</div></div>'
            f'<div class="mc-cap-card"><div class="mc-cap-label">Edited caption</div>'
            f'<div class="mc-cap-text">{html.escape(cap_out["edited_caption"])}</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mc-sec-title">Rank breakdown</div>', unsafe_allow_html=True)
        breakdown_rows = []
        for item in top_items:
            g_idx = int(item["gallery_idx"])
            breakdown_rows.append(
                {
                    "Rank": f"{int(item['final_rank']):02d}",
                    "Image": str(idx_to_id.get(g_idx, g_idx)),
                    "Path A": f"{item['rank_a']:02d}" if item["rank_a"] is not None else ">500",
                    "Path B": f"{item['rank_b']:02d}" if item["rank_b"] is not None else ">500",
                    "Score": f"{float(item['fused_score']):.5f}",
                }
            )
        st.dataframe(pd.DataFrame(breakdown_rows), width="stretch", hide_index=True)

        st.markdown('<div class="mc-sec-title">Single-path top 5</div>', unsafe_allow_html=True)
        col_path_a, col_path_b = st.columns(2, gap="large")
        with col_path_a:
            st.markdown('<div class="mc-path-label">Path A &middot; Auto edited caption</div>', unsafe_allow_html=True)
            st.markdown(
                _render_contact_sheet([int(i) for i in search_out["top_a"][:5]], thumb_store, compact=True),
                unsafe_allow_html=True,
            )
        with col_path_b:
            st.markdown('<div class="mc-path-label">Path B &middot; Delta-text composition</div>', unsafe_allow_html=True)
            st.markdown(
                _render_contact_sheet([int(i) for i in search_out["top_b"][:5]], thumb_store, compact=True),
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
