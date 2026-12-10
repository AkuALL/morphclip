# MorphCLIP: Training-Free Composed Image Retrieval at 50K Scale via VLM Auto-Editing & Adaptive Dual-Path Fusion

A **training-free**, end-to-end **Zero-Shot Composed Image Retrieval (CIR)** engine built on frozen **OpenCLIP (`ViT-B/32`, `laion2b_s34b_b79k`)**, **Gemini 2.5 Flash** automated visual caption editing, **FAISS (`IndexFlatIP`)**, and two problem-driven algorithmic improvements (**Delta-Text Composition** and **Confidence-Weighted Adaptive RRF**), benchmarked from **6,346** fashion products up to **50,000 real-world images** on a single consumer laptop GPU.

![MorphCLIP Live Demo](figures/demo.gif)

---

## 1. Plain-English Overview (For Non-Technical Readers)

### What Does This Project Do?
Imagine shopping online or searching a massive photo library. You already have a **reference photo** you mostly like, and you want to find another photo that keeps almost everything the same *except for one or two specific changes*:

- **Real-world search:** *"Here is a photo of one dog lying on a couch — find me a photo of **the same dog sitting outdoors in the snow**."*
- **Fashion search:** *"Here is a peach Hawaiian shirt with black palm trees — find me **the same style in blue with white palm trees**."*

This task is called **Composed Image Retrieval (CIR)**. Neither standard search method solves it alone:
1. **Reverse Image Search alone** only finds near-duplicates of the original photo (e.g., it keeps the couch or the peach color).
2. **Text Search alone** forgets all the unmentioned visual details in the reference photo (dog breed, camera framing, shirt cut, texture).

This project builds a **dual-path search engine** that combines **both** visual anchoring and natural-language edits—without training any neural network from scratch.

### Why "Training-Free" Matters
Traditional CIR systems require training custom multimodal fusion networks on large paired datasets for days on multi-GPU servers. Instead, this system is **100% training-free**:
- **Zero fine-tuning:** All visual and text representations come straight from a frozen pretrained CLIP model.
- **Consumer hardware friendly:** Runs on a single **NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)**.
- **Instant search at 50K scale:** Searches **50,000 real-world images** in **~4.4 ms** per query after offline feature extraction.

### Project Highlights (TL;DR)
- **End-to-End Automation:** Eliminates manual caption writing using **Gemini 2.5 Flash** with structured JSON outputs and persistent SHA-256 disk caching.
- **Scale-Up to 50,000 Real-Life Images:** Expands from a 6,346-image fashion validation set (`v1`) to a **50,000-image open-domain catalog** combining **CIRR** (21,551 real-world images) and **MS COCO `test2017`** distractors (28,449 images).
- **Problem-Driven Algorithmic Fixes:** Diagnoses two failure modes in `v1` (*Reference-Image Dominance* and *Negative Fusion Trade-Off*) and resolves them in `v2` via **Delta-Text Composition** and **Confidence-Weighted Adaptive Reciprocal Rank Fusion (Adaptive RRF)**.
- **Key Empirical Discovery (*Scale-Dependent Fusion Crossover*):** At 2.3K images, text-only retrieval (**Auto Edited Caption**) wins; when scaled **20× to 50,000 images**, text-only retrieval suffers from semantic collisions against COCO distractors, and **Adaptive Dual-Path Fusion overtakes every single-path method and equal-weight fusion** (`9.0%` R@1, `0.1730` MRR).
- **Interactive Demo & Engineering Rigor:** Unified **56,346-image** Streamlit app (`app.py`) with clean **Results** and **Details** tabs + `7/7` passing `pytest` unit tests.

---

## 2. Project Evolution & Claim Boundaries

This repository evolved across two structured iterations inspired by **WISER (CVPR 2026)**. It is an independent engineering & empirical study—**not** a full reproduction of the original WISER system.

| Component | WISER (CVPR 2026 Original) | v1: FashionIQ Mini-Project | v2: 50K Real-Life CIR Engine (Current) |
|---|---|---|---|
| **Visual Editor / Captioner** | BAGEL (generative image editor) + BLIP-2 | Manually authored `edited_caption` | **Automated Gemini 2.5 Flash** (structured JSON + SHA-256 disk cache) |
| **Image Editing** | Generates synthetic target image | Not performed | Not performed (pure embedding/text-space adaptation) |
| **Path A (Text-Anchored)** | Edited caption retrieval | Edited caption retrieval | Auto-edited caption retrieval |
| **Path B (Image-Anchored)** | Edited-image retrieval | Linear Image-Text Composition `v_r + λ·v_t` | **Delta-Text Composition** `v_r + λ·(v_edited - v_ref)` |
| **Verifier / Refiner** | Qwen2.5-VL-7B + GPT-4o (multi-round) | None | None (single-pass low-latency design) |
| **Fusion Mechanism** | Confidence-based Adaptive Fusion | Equal-Weight Dual-Path RRF (`k = 60`) | **Confidence-Weighted Adaptive RRF** (z-score peakedness) |
| **Vector Search Backend** | Standard dense search | Brute-force NumPy | **FAISS `IndexFlatIP`** + NumPy benchmark |
| **Dataset & Scale** | Full CIRR, FashionIQ, CIRCO | FashionIQ `shirt` val (`6,346` images, `N = 30`) | **CIRR + COCO (`50,000` images, `N = 200` across 2.3K → 21.5K → 50K)** |

> **Claim Boundaries (Scientific Honesty):**
> 1. **Not a full WISER reproduction:** No generative image editing (BAGEL) or iterative VLM verification/refinement loops are used.
> 2. **v1 FashionIQ (`N = 30`, `6,346` gallery):** An anti-leakage controlled study on a deterministic `seed=42` subset of `shirt` validation pairs—not directly comparable to full-split FashionIQ leaderboard tables.
> 3. **v2 CIRR + COCO (`N = 200`):** The `2.3K` tier follows standard CIRR validation gallery membership (`R@K` + `R_subset@1,2,3`). The `21.5K` and `50K (+COCO)` tiers are **controlled distractor scaling stress-tests** designed to measure accuracy degradation and vector search latency under 20× catalog growth.

---

## 3. System Architecture & Pipeline

The system separates **offline indexing** (executed once per catalog) from **online dual-path query execution** (executed per user query in milliseconds).

```mermaid
flowchart LR
    subgraph Offline["Offline Indexing Pipeline (Run Once)"]
        Imgs["50,000 Catalog Images\n(CIRR + COCO)"] --> ClipImg["OpenCLIP ViT-B/32\nBatched FP16 GPU"]
        ClipImg --> NormEmb["L2-Normalized Embeddings\n(50,000 × 512 float32)"]
        NormEmb --> FaissIdx["FAISS IndexFlatIP\n(0.42s build)"]
    end

    subgraph Online["Online Dual-Path Query Pipeline"]
        Ref["Reference Image (I_r)"] --> Gemini["Gemini 2.5 Flash Auto-Editor\n+ SHA-256 Disk Cache"]
        Mod["Modification Text (T_edit)"] --> Gemini
        Gemini -->|"T_ref, T_edited"| PathA["Path A: Edited Caption\nq_A = Norm(CLIP_txt(T_edited))"]

        Ref --> RefEnc["CLIP Image Encoder (v_r)"]
        Gemini -->|"T_ref, T_edited"| PathB["Path B: Delta-Composed\nq_B = Norm(v_r + λ·(v_edited - v_ref))"]
        RefEnc --> PathB

        PathA -->|"Top-500 Pool (S_A, r_A)"| FaissIdx
        PathB -->|"Top-500 Pool (S_B, r_B)"| FaissIdx
        FaissIdx --> Adapt["Confidence-Weighted Adaptive RRF\n(c_A, c_B → w_A, w_B)"]
        Adapt --> Out["Top-K Ranked Results\n+ Rank-Shift Explainability"]
    end
```

---

## 4. Deep Technical & Mathematical Formulation

### 4.1 Shared Embedding Space & Similarity
Using OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`), every gallery image $I_i$ is encoded once into a 512-dimensional unit hypersphere:

$$v_i = \operatorname{Norm}\!\left(\operatorname{CLIP}_{\text{img}}(I_i)\right) \in \mathbb{R}^{512}, \qquad \|v_i\|_2 = 1$$

Because all vectors are L2-normalized, exact cosine similarity reduces to inner product (`IndexFlatIP` in FAISS):

$$S(q, v_i) = q^\top v_i$$

### 4.2 Path A — Automated Edited Caption Retrieval
In `v1`, `edited_caption` was authored manually. In `v2`, [src/caption_editor.py](src/caption_editor.py) automates this with **Gemini 2.5 Flash** (`temperature=0.1`, `response_mime_type="application/json"`). Given $(I_r, T_{\text{edit}})$ resized to $\le 512\text{px}$, the prompt enforces:
1. Both `reference_caption` ($T_{\text{ref}}$) and `edited_caption` ($T_{\text{edited}}$) must be concrete, visual, and **under 28 words** to stay cleanly inside CLIP's 77-token context window.
2. Meta-phrases (*"change it to"*, *"instead of"*) are forbidden; negations must be rewritten positively (describing what **is** visible in the target scene).
3. Responses are cached permanently using a deterministic 24-character SHA-256 key over `(model_name, domain, image_hash_or_id, normalized_modification_text)`.

Path A's query vector is then:

$$q_A = \operatorname{Norm}\!\left(\operatorname{CLIP}_{\text{txt}}(T_{\text{edited}})\right)$$

### 4.3 Path B — From Linear Composition to Delta-Text Composition
A standard training-free baseline (**Linear Image-Text Composition**) adds the modification text vector directly to the reference image vector:

$$q_B^{\text{lin}} = \operatorname{Norm}\!\left(v_r + \lambda \, \operatorname{Norm}(\operatorname{CLIP}_{\text{txt}}(T_{\text{edit}}))\right)$$

**Why Linear Composition fails (The Modality-Gap Problem):** In CLIP's contrastive space, image embeddings and text embeddings occupy distinct cones separated by a constant *modality gap* vector. Consequently, $v_r + \lambda v_{\text{mod}}$ remains geometrically anchored near the visual cone of $v_r$. In our `v1` experiment, **Linear Image-Text Composition** ranked the **unchanged reference image at Rank #1 in 30 / 30 queries** (`0.00%` R@1). Even when excluding the reference image in CIRR, linear composition struggles to suppress attributes that were supposed to be removed or replaced.

**Solution (Delta-Text Composition):** Implemented in `compose_delta()` inside [src/retrieval_engine.py](src/retrieval_engine.py), we compute the semantic displacement between the auto-generated edited and reference captions:

$$v_{\text{ref}} = \operatorname{Norm}(\operatorname{CLIP}_{\text{txt}}(T_{\text{ref}})), \qquad v_{\text{edited}} = \operatorname{Norm}(\operatorname{CLIP}_{\text{txt}}(T_{\text{edited}}))$$

$$q_B^{\Delta} = \operatorname{Norm}\!\left(v_r + \lambda \,(v_{\text{edited}} - v_{\text{ref}})\right)$$

Geometrically, subtracting two normalized text vectors ($v_{\text{edited}} - v_{\text{ref}}$) **cancels the shared text-modality offset** while creating a directional edit vector: positive along new target attributes and negative along replaced reference traits.

### 4.4 Fusion — From Equal-Weight Dual-Path RRF to Confidence-Weighted Adaptive RRF
**Equal-Weight Reciprocal Rank Fusion (Static RRF):** Combines rankings $r_A(d), r_B(d)$ from both paths without requiring calibrated similarity distributions:

$$\operatorname{RRF}_{\text{static}}(d) = \frac{1}{k + r_A(d)} + \frac{1}{k + r_B(d)}, \qquad k = 60$$

**Why Equal-Weight Fusion fails (`Negative Fusion Trade-Off`):** Equal `50/50` weights assume both paths are equally reliable on every query. When one path hits a high-confidence match at Rank `#1` while the other path is confused by a distracting visual pattern (e.g., `Q001` in `v1` or `CIRR_0022` in `v2`), equal weighting pulls the true target down.

**Solution (Confidence-Weighted Adaptive RRF):** Implemented in `compute_path_confidence()` and `adaptive_rrf()` in [src/retrieval_engine.py](src/retrieval_engine.py):
1. **Scale-Invariant Peakedness Confidence:** For each path $p \in \{A, B\}$, we examine the top $M=100$ finite candidate scores and measure how sharply the top $K_{\text{head}}=5$ scores stand out above the local candidate background (z-score margin, eliminating raw cosine scale differences between image-text and composed queries):

   $$c_p = \max\!\left(0,\; \frac{\bar{s}_{1:5}^{(p)} - \bar{s}_{1:100}^{(p)}}{\sigma_{1:100}^{(p)} + \epsilon}\right)$$

2. **Temperature-Scaled Adaptive Weights:** Using temperature $\tau = 0.75$ and safe bounds $[0.20, 0.80]$ so neither path is completely silenced:

   $$w_A = \operatorname{clip}\!\left(\frac{1}{1 + \exp\!\left(-(c_A - c_B)/\tau\right)},\; 0.20,\; 0.80\right), \qquad w_B = 1 - w_A$$

3. **Weighted RRF Score:**

   $$\operatorname{RRF}_{\text{adapt}}(d) = \frac{2 w_A}{k + r_A(d)} + \frac{2 w_B}{k + r_B(d)}$$

   Notice that when $c_A = c_B$, $w_A = w_B = 0.5$ and $\operatorname{RRF}_{\text{adapt}}$ reduces identically to $\operatorname{RRF}_{\text{static}}$.

### 4.5 Evaluation Metrics & Statistical Rigor
- **Global `Recall@K` ($K \in \{1, 5, 10, 50\}$):** Fraction of queries where the ground-truth target appears in the top-$K$ retrieved images (with the reference image excluded under standard CIRR protocol).
- **Fine-Grained `R_subset@K` ($K \in \{1, 2, 3\}$):** CIRR-specific metric evaluating whether the target outranks 5 visually similar distractor images in its curated 6-image `img_set`.
- **Mean Reciprocal Rank (`MRR`):** $\frac{1}{N}\sum_{i=1}^N \frac{1}{\text{rank}_i}$.
- **95% Percentile Bootstrap Confidence Intervals:** Computed over `1,000` bootstrap resamples (`seed=42`) in `summarize_ranks()` to quantify uncertainty on finite evaluation samples.

---

## 5. Dataset Engineering & Contiguous Prefix-Slicing Design

### 5.1 v1 Dataset: FashionIQ `shirt` Validation
- **Source:** [`Physicsmile/WISER`](https://huggingface.co/datasets/Physicsmile/WISER) (`fashion-iq.7z`).
- **Gallery:** All **6,346** validated `shirt` validation images (`artifacts/gallery_index.csv`).
- **Queries:** **30** deterministically sampled pairs (`seed=42`) in [`data/queries.csv`](data/queries.csv) with manually authored `reference_caption` and `edited_caption` created strictly from a reference-only contact sheet (`artifacts/reference_contact_sheet.png`) before viewing any targets.

### 5.2 v2 Dataset: 50,000 Real-Life Images (`CIRR + COCO`)
Built by [src/prepare_cirr_50k.py](src/prepare_cirr_50k.py) into a single **contiguous, deterministic index** (`artifacts/cirr_50k_index.csv`):

| Slice Range | Count | Source | Purpose |
|---|---:|---|---|
| `0 .. 2,296` | **2,297** | CIRR `val` (`dev`) | Standard CIRR validation gallery benchmark (`R@K` & `R_subset@K`) |
| `2,297 .. 21,550` | **19,254** | CIRR `train` + `test1` | Full CIRR real-life image pool (`21,551` cumulative) |
| `21,551 .. 49,999` | **28,449** | MS COCO `test2017` (`seed=42`) | Open-domain real-world distractors (animals, vehicles, food, scenes) |
| **Total Gallery** | **50,000** | Unified real-life catalog | Stress-test robustness & FAISS search latency at 50K scale |

- **Why contiguous ordering matters:** CLIP `ViT-B/32` features are extracted **once** for all 50,000 images (`610.28 s`, `12.21 ms/image` in FP16 on RTX 4050; norms strictly `1.00000`) and stored in `artifacts/cirr_50k_vit_b_32_embeddings.npy` + `artifacts/cirr_50k_vit_b_32.faiss` (`0.422 s` build). All three scaling tiers (`2.3K → 21.5K → 50K`) are then evaluated via zero-copy prefix slicing on the exact same validated embeddings.
- **Queries:** `300` deterministically sampled CIRR validation queries (`seed=42`) in [`data/cirr_queries.csv`](data/cirr_queries.csv); the first `N = 200` are evaluated end-to-end with Gemini 2.5 Flash auto-captions (`results/cirr_queries_with_captions.csv`).

---

## 6. Experimental Results — v2: 50K Real-Life CIR (`CIRR + COCO`, `N = 200`)

All v2 experiments ran on **NVIDIA GeForce RTX 4050 Laptop GPU** (`PyTorch 2.6.0+cu124`, `open_clip_torch`, `faiss-cpu 1.16.1`, `λ = 1.0`, `RRF k = 60`, `95% Bootstrap CI` over `1,000` resamples). Full raw tables live in [`results/cirr_50k_metrics_vit_b_32.csv`](results/cirr_50k_metrics_vit_b_32.csv) and [`results/faiss_latency_vit_b_32.csv`](results/faiss_latency_vit_b_32.csv).

### 6.1 Retrieval Accuracy Across 3 Gallery Scales (`2.3K → 21.5K → 50K`)

| Gallery Scale | Method | R@1 (%) | R@5 (%) | R@10 (%) | R@50 (%) | MRR | Mean Rank | Median Rank | R_sub@1 | R_sub@2 | R_sub@3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CIRR Val (2.3K)** | Auto Edited Caption | **22.0** ±6.0 | **57.0** ±7.0 | **67.5** ±6.8 | **93.5** ±3.3 | **0.3773** ±0.052 | 16.1 | **4.0** | **54.0** | **77.0** | **87.0** |
| **CIRR Val (2.3K)** | Linear Composition | 11.5 ±4.5 | 42.0 ±7.0 | 61.5 ±6.8 | 86.0 ±4.8 | 0.2686 ±0.042 | 34.7 | 7.0 | 32.5 | 60.5 | 77.5 |
| **CIRR Val (2.3K)** | **Delta-Text Composition** | **16.5** ±5.0 | 44.0 ±6.8 | 57.5 ±6.5 | 85.0 ±5.0 | **0.2995** ±0.047 | 30.1 | 7.0 | **39.5** | **66.5** | **80.5** |
| **CIRR Val (2.3K)** | Equal-Weight Dual-Path RRF | 20.0 ±5.8 | 51.5 ±7.0 | 65.0 ±6.5 | 93.5 ±3.3 | 0.3434 ±0.049 | **16.1** | 5.0 | 46.0 | 74.0 | 84.5 |
| **CIRR Val (2.3K)** | Adaptive Dual-Path RRF | 19.5 ±5.5 | 53.5 ±7.0 | 64.5 ±6.5 | 92.5 ±3.5 | 0.3461 ±0.051 | 16.1 | 5.0 | 46.0 | 76.0 | 85.5 |
| **CIRR Full (21.5K)** | Auto Edited Caption | 9.5 ±4.0 | **29.5** ±6.3 | **38.0** ±6.5 | 64.0 ±6.5 | **0.1864** ±0.043 | **128.2** | **22.0** | — | — | — |
| **CIRR Full (21.5K)** | Linear Composition | 5.5 ±3.3 | 18.5 ±5.3 | 29.5 ±6.3 | 52.5 ±7.0 | 0.1275 ±0.033 | 296.6 | 47.0 | — | — | — |
| **CIRR Full (21.5K)** | Delta-Text Composition | 7.5 ±3.8 | 22.5 ±5.8 | 28.5 ±6.0 | 51.5 ±6.8 | 0.1451 ±0.037 | 268.7 | 47.5 | — | — | — |
| **CIRR Full (21.5K)** | Equal-Weight Dual-Path RRF | **10.0** ±4.0 | 25.5 ±6.3 | 33.5 ±6.8 | **64.5** ±6.8 | 0.1835 ±0.042 | 131.7 | 27.0 | — | — | — |
| **CIRR Full (21.5K)** | Adaptive Dual-Path RRF | **10.0** ±4.0 | 25.0 ±6.0 | 34.0 ±6.5 | 60.5 ±6.5 | 0.1844 ±0.042 | 136.3 | 25.0 | — | — | — |
| **CIRR + COCO (50K)** | Auto Edited Caption | 7.5 ±3.8 | **27.5** ±6.3 | **35.5** ±6.8 | **59.0** ±6.8 | 0.1659 ±0.039 | 283.1 | 29.5 | — | — | — |
| **CIRR + COCO (50K)** | Linear Composition | 5.5 ±3.3 | 18.0 ±5.3 | 28.0 ±6.3 | 49.0 ±7.0 | 0.1231 ±0.033 | 577.6 | 52.0 | — | — | — |
| **CIRR + COCO (50K)** | Delta-Text Composition | 7.5 ±3.8 | 21.0 ±5.8 | 28.0 ±6.0 | 49.0 ±6.8 | 0.1393 ±0.037 | 491.3 | 54.5 | — | — | — |
| **CIRR + COCO (50K)** | Equal-Weight Dual-Path RRF | 8.5 ±3.8 | 25.5 ±6.3 | 32.0 ±6.5 | **59.0** ±6.5 | 0.1702 ±0.040 | **264.5** | **28.5** | — | — | — |
| **CIRR + COCO (50K)** | **Adaptive Dual-Path RRF** | **9.0** ±3.8 | 25.5 ±6.0 | 32.5 ±6.5 | 57.0 ±7.0 | **0.1730** ±0.041 | 269.8 | 32.0 | — | — | — |

![MorphCLIP 50K Summary](figures/morphclip_50k_summary.png)

![CIRR Val Comparison](figures/cirr_val_comparison_vit_b_32.png)

![CIRR 50K Scaling and FAISS Latency](figures/cirr_50k_scaling_vit_b_32.png)

### 6.2 Vector Search Latency: FAISS `IndexFlatIP` vs Brute-Force NumPy

| Scale | Gallery Size | NumPy Top-50 (ms) | FAISS Top-50 (ms) | Speedup |
|---|---:|---:|---:|---:|
| CIRR Val (2.3K) | 2,297 | 0.135 | **0.111** | 1.21× |
| CIRR Full (21.5K) | 21,551 | 1.931 | **1.676** | 1.15× |
| CIRR + COCO (50K) | 50,000 | **4.208** | 4.401 | 0.96× |

**Systems Engineering Takeaway:** At 50,000 × 512 `float32` vectors (~100 MB matrix), exact inner-product scan is **memory-bandwidth bound**, so NumPy's OpenBLAS `gemv` and FAISS `IndexFlatIP` perform almost identically (**~4.2–4.4 ms**). FAISS shines primarily for persistence, clean index abstraction, and seamless migration to approximate indexes (`IndexIVFFlat` / `IndexHNSWFlat`) once catalogs scale beyond 100K–1M+ items.

### 6.3 Key Findings & Real Query Case Studies

1. **Delta-Text Composition consistently outperforms Linear Image-Text Composition:**
   - Across all three scales, **Delta-Text Composition** boosts R@1 by **+2.0 to +5.0 pp** (`11.5% → 16.5%` at 2.3K; `5.5% → 7.5%` at 21.5K and 50K) and improves CIRR fine-grained `R_sub@1` by **+7.0 pp** (`32.5% → 39.5%`).
   - *Concrete examples (`results/cirr_val_details_vit_b_32.csv`):*
     - **`CIRR_0021`** (*"Show the dog sitting in the snow instead of on top of a person on a couch"*): Linear Composition lands at `#6`, whereas subtracting the couch caption via Delta-Text Composition jumps straight to **`#1`**.
     - **`CIRR_0020`** (woman in bath towel → three girls in bikinis from behind): Linear Composition `#7` → Delta-Text Composition **`#1`**.
2. **Scale-Dependent Fusion Crossover (`2.3K` vs `50K`):**
   - On a clean 2.3K gallery, **Auto Edited Caption** alone leads (`22.0%` R@1, `0.3773` MRR).
   - However, when scaling **20× to 50,000 real-world images**, text-only retrieval drops sharply (`22.0% → 7.5%` R@1) because short captions collide semantically with thousands of similar COCO distractors. At **50K**, visual grounding from Path B breaks ties, and **Adaptive Dual-Path RRF achieves the highest R@1 (`9.0%`) and highest MRR (`0.1730`)** overall.
3. **Adaptive Dual-Path RRF Beats Equal-Weight Fusion on MRR at Every Scale:**
   - `MRR`: `0.3461` vs `0.3434` (2.3K), `0.1844` vs `0.1835` (21.5K), and `0.1730` vs `0.1702` (50K).
   - *Rescue examples:*
     - **`CIRR_0022`** (dip bowl → potato slices shaped like roses): Auto Edited Caption `#2`, Delta-Text Composition `#73` → Equal-Weight RRF `#21` → **Adaptive Dual-Path RRF `#11`** (`w_A = 0.6152` automatically trusts sharper Path A).
     - **`CIRR_0008`** (Dior cologne bottle → different container shapes lined up): Auto Edited Caption `#12`, Delta-Text Composition `#6` → Equal-Weight RRF `#8` → **Adaptive Dual-Path RRF `#6`** (`w_B = 0.7948` trusts sharper Path B).
   - *Synergistic Dual-Path win:* **`CIRR_0015`** (single pencil case → multiple unzipped colored pencil cases): Auto Edited Caption `#2`, Delta-Text Composition `#4` → **Both Dual-Path RRF methods `#1`**.
4. **Honest Failure Analysis — When Caption Editing Breaks (`CIRR_0012`):**
   - In **`CIRR_0012`**, the reference image is a black Motorola RAZR flip phone, while the noisy CIRR instruction asks to *"Show the coffee maker with the white cup below it"* (an unrelated scene jump). Gemini kept the flip phone description in `edited_caption`, leaving Auto Edited Caption at `#42` and Adaptive RRF at `#30`. Similarly, in **`CIRR_0003`** (*"photo is not edited with [s]tickers"*), Auto Edited Caption hits `#114` while Delta-Text Composition (`#10`) partially rescues Equal-Weight RRF (`#13`) and Adaptive RRF (`#25`).

---

## 7. Experimental Results — v1: FashionIQ Shirt Baseline Study (`N = 30`, Gallery = `6,346`)

The original `v1` study established the anti-leakage methodology, exposed **Reference-Image Dominance** in **Linear Image-Text Composition**, and motivated the `v2` algorithmic fixes.

### Main Comparison (`N = 30`, Gallery = `6,346`)

| Method | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Median Rank | Avg. Retrieval Time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Edited Caption (Path A)** | **13.33** | 16.67 | 23.33 | 0.1599 | 77.5 | 10.365 |
| **Linear Image-Text Composition (Path B, $\lambda = 1.0$)** | 0.00 | 20.00 | 20.00 | 0.0928 | 124.5 | 15.049 |
| **Equal-Weight Dual-Path RRF ($k = 60$)** | 10.00 | **30.00** | **33.33** | **0.1744** | **45.0** | 25.819 |

### Inference Latency Breakdown (`v1`, RTX 4050)
- **Offline Gallery Extraction (6,346 images):** `30.8334 s` (`4.859 ms/image`)
- **Per-Query Retrieval Breakdown:**
  - **Edited Caption:** `9.016 ms` query embed + `1.349 ms` search = **`10.365 ms`**
  - **Linear Image-Text Composition:** `13.594 ms` query embed + `1.455 ms` search = **`15.049 ms`**
  - **Equal-Weight Dual-Path RRF:** Path A + Path B + `0.405 ms` RRF fusion = **`25.819 ms`**

### $\lambda$ Sensitivity Analysis (FashionIQ Validation Subset)

| $\lambda$ | Method | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Mean Rank |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | Composed Embedding | 0.00 | 16.67 | 20.00 | 0.0631 | 895.13 |
| 0.5 | Dual-Path + RRF | **13.33** | 23.33 | 26.67 | **0.1963** | 287.60 |
| 1.0 | Composed Embedding | 0.00 | 20.00 | 20.00 | 0.0928 | 671.03 |
| 1.0 | Dual-Path + RRF | 10.00 | **30.00** | 33.33 | 0.1744 | 271.93 |
| 1.5 | Composed Embedding | 0.00 | 20.00 | 23.33 | 0.1051 | **555.23** |
| 1.5 | Dual-Path + RRF | 10.00 | 23.33 | **36.67** | 0.1730 | **267.00** |

![Method Comparison and Lambda Ablation](figures/method_comparison.png)

![Retrieval Examples](figures/retrieval_examples.png)

![Failure Analysis](figures/failure_analysis.png)

- **Reference-Image Dominance (Linear Composition):** Linear Image-Text Composition ranked the unchanged reference image `#1` in **30 / 30 queries** (`0.00%` R@1); Dual-Path RRF eliminated `#1` self-leakage (`0 / 30`, mean ref rank `19.33`), lifting R@5 to `30.00%` and R@10 to `33.33%`.
- **Complementary Boosts:** `Q004` (Edited Caption `#22`, Linear `#136` → Dual-Path `#3`), `Q007` (Edited Caption `#33`, Linear `#17` → Dual-Path `#2`), `Q014` (Edited Caption `#7`, Linear `#2` → Dual-Path `#1`).
- **Negative Fusion Trade-Off (`Q001`):** Edited Caption `#1` vs Linear `#104` pulled Equal-Weight RRF down to `#23`—directly motivating **Adaptive Dual-Path RRF** in `v2`.
- **CLIP Limitations (`Q006`, `Q029`):** Cross-style jumps (`Q006`) and negations (`"not a bag"` in `Q029`) expose CLIP's bag-of-words blindness.

---

## 8. Interactive Demo (`app.py`) — Unified 56K Black-Box Search & Details Tabs

Launch the Streamlit interface to run live queries against a single unified **56,346-image** FAISS index (**50,000 CIRR + COCO** real-world photos merged with **6,346 FashionIQ** catalog items), using either curated samples or **any uploaded image**:

- **`Results` Tab (Black-Box Experience):** Quiet light-table contact sheet showing the Top-K matching images immediately without technical clutter.
- **`Details` Tab:**
  - Displays adaptive fusion weights (`Path A` vs `Path B`), confidence scores, retrieval latency (CLIP + FAISS), and caption source.
  - Shows a visual fusion balance bar with a plain-English interpretation, auto-generated `Reference caption` and `Edited caption`, a per-result `Rank breakdown` table, and side-by-side `Single-path top 5` contact sheets (**Auto edited caption** vs **Delta-text composition**).

![MorphCLIP Results Tab](figures/demo_results.png)

![MorphCLIP Details Tab](figures/demo_details.png)

---

## 9. Project Structure

```text
WISER-Inspired-CLIP/
├── .streamlit/
│   └── config.toml                                # Light graphite editorial Streamlit theme
├── artifacts/
│   ├── caption_cache_cirr.json                  # Persistent Gemini JSON caption cache (200 CIRR queries)
│   ├── cirr_50k_index.csv                       # Contiguous 50K gallery index (2.3K + 19.2K + 28.4K COCO)
│   ├── cirr_val_index.csv / cirr_full_index.csv # Prefix slice indices
│   ├── cirr_50k_meta.json                       # Exact split counts and seed metadata
│   ├── cirr_50k_vit_b_32_embeddings.npy         # 50,000 × 512 float32 embeddings (git-ignored)
│   ├── cirr_50k_vit_b_32.faiss                  # FAISS IndexFlatIP (git-ignored)
│   ├── cirr_50k_vit_b_32_timing_stats.json      # 50K GPU extraction & FAISS build stats
│   ├── gallery_embeddings.npy                   # v1 FashionIQ 6,346 embeddings
│   ├── gallery_index.csv                        # v1 FashionIQ gallery index
│   ├── reference_contact_sheet.png              # v1 anti-leakage reference sheet
│   ├── sampled_queries_meta.json                # v1 query metadata
│   └── timing_stats.json                        # v1 timing breakdown
├── data/
│   ├── cirr_queries.csv                         # 300 deterministically sampled CIRR val queries
│   └── queries.csv                              # v1 30 leak-free FashionIQ queries
├── figures/
│   ├── demo.gif                                   # End-to-end MorphCLIP UI recording (9.7s)
│   ├── demo_results.png                           # Results contact-sheet screenshot (56.3K index)
│   ├── demo_details.png                           # Details tab screenshot (weights, balance bar, captions)
│   ├── morphclip_50k_summary.png                  # 50K Recall@1 & MRR horizontal summary card
│   ├── cirr_val_comparison_vit_b_32.png           # v2 CIRR Val Recall@K (±95% CI) & R_subset@K
│   ├── cirr_50k_scaling_vit_b_32.png              # v2 2.3K→50K crossover curve & FAISS latency
│   ├── method_comparison.png                      # v1 comparison & lambda ablation
│   ├── retrieval_examples.png                     # v1 Top-5 retrieval examples
│   └── failure_analysis.png                       # v1 error cases
├── notebooks/
│   └── WISER_Inspired_Dual_Path_CLIP.ipynb      # v1 exploratory notebook
├── results/
│   ├── cirr_50k_metrics_vit_b_32.csv            # v2 full metrics + 95% Bootstrap CIs
│   ├── cirr_queries_with_captions.csv           # v2 queries paired with Gemini captions
│   ├── cirr_val_details_vit_b_32.csv            # v2 per-query ranks and adaptive weights
│   ├── faiss_latency_vit_b_32.csv               # v2 FAISS vs NumPy Top-50 search timing
│   ├── lambda_ablation.csv                      # v1 lambda ablation
│   ├── metrics.csv                              # v1 main metrics
│   └── retrieval_results.csv                    # v1 per-query ranks
├── src/
│   ├── retrieval_engine.py                      # Core normalization, Linear/Delta composition, Static/Adaptive RRF, FAISS, CI
│   ├── caption_editor.py                        # Gemini 2.5 Flash structured JSON editor + disk cache
│   ├── prepare_cirr_50k.py                      # Resumable CIRR + COCO 50K builder
│   ├── extract_gallery.py                       # Multi-dataset batched FP16 OpenCLIP + FAISS builder
│   ├── run_cirr_benchmark.py                    # v2 2.3K→21.5K→50K benchmark & latency runner
│   ├── visualize_cirr.py                        # v2 figure generator
│   ├── prepare_dataset.py                       # v1 FashionIQ setup
│   ├── run_experiments.py                       # v1 FashionIQ runner
│   └── visualize.py                             # v1 figure generator
├── tests/
│   └── test_retrieval_engine.py                 # 7 pytest unit tests (delta, adaptive RRF, FAISS, CI)
├── .env.example                                 # Template for GEMINI_API_KEY
├── app.py                                       # Unified 56.3K Streamlit app (Results + Details tabs)
├── requirements.txt
└── README.md
```

---

## 10. Reproduction & Testing Guide

### 10.1 Environment Setup
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# Configure Gemini API key (required for live caption generation on uncached queries)
Copy-Item .env.example .env
# Edit .env and set: GEMINI_API_KEY=<your_api_key>
```

### 10.2 Run Unit Tests
```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

### 10.3 Reproduce v2: 50K Real-Life CIR (`CIRR + COCO`)
```powershell
# 1. Download CIRR (4.55 GB) + 28,449 COCO test2017 distractors -> 50,000 images
.venv\Scripts\python.exe src\prepare_cirr_50k.py --target-total 50000 --num-queries 300

# 2. Extract 50K CLIP ViT-B/32 embeddings (FP16 GPU) & build FAISS IndexFlatIP
.venv\Scripts\python.exe src\extract_gallery.py --dataset cirr_50k --backbone vit_b_32 --batch-size 128 --num-workers 0

# 3. Run Gemini auto-captioning, 2.3K -> 21.5K -> 50K benchmark, and FAISS vs NumPy timing
# (Uses cached captions in artifacts/caption_cache_cirr.json if already populated; pass --skip-gemini to run strictly from cache)
.venv\Scripts\python.exe src\run_cirr_benchmark.py --backbone vit_b_32 --num-queries 200

# 4. Generate v2 comparison and scaling figures
.venv\Scripts\python.exe src\visualize_cirr.py --backbone vit_b_32
```

### 10.4 Reproduce v1: FashionIQ Shirt Baseline
```powershell
.venv\Scripts\python.exe src\prepare_dataset.py
.venv\Scripts\python.exe src\extract_gallery.py --dataset fashioniq_shirt --backbone vit_b_32 --batch-size 64 --num-workers 0
.venv\Scripts\python.exe src\run_experiments.py
.venv\Scripts\python.exe src\visualize.py
```

### 10.5 Launch Interactive Streamlit App
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

---

## References

1. Wang et al. (2026). *WISER: Wider Search, Deeper Thinking, and Adaptive Fusion for Training-Free Zero-Shot Composed Image Retrieval*, CVPR 2026. ([Official WISER GitHub](https://github.com/Physicsmile/WISER) | [Hugging Face Dataset](https://huggingface.co/datasets/Physicsmile/WISER))
2. Liu et al. (2021). *Image Retrieval on Real-Life Images with Pre-Trained Vision-and-Language Models (CIRR)*, ICCV 2021.
3. Wu et al. (2021). *Fashion IQ: A New Dataset Towards Retrieving Images by Natural Language Feedback*, CVPR 2021.
4. Lin et al. (2014). *Microsoft COCO: Common Objects in Context*, ECCV 2014.
5. Cherti et al. (2023). *Reproducible Scaling Laws for Contrastive Language-Image Learning (OpenCLIP)*, CVPR 2023. ([OpenCLIP](https://github.com/mlfoundations/open_clip))
6. Cormack, Clarke, & Buettcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009.
7. Johnson, Douze, & Jégou (2019). *Billion-Scale Similarity Search with GPUs (FAISS)*, IEEE TBD.
