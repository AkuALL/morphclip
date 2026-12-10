"""Extract and cache L2-normalized OpenCLIP embeddings + FAISS IndexFlatIP for any gallery."""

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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from retrieval_engine import HAS_FAISS, VectorSearchIndex

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

BACKBONES: dict[str, tuple[str, str]] = {
    "vit_b_32": ("ViT-B-32", "laion2b_s34b_b79k"),
    "vit_l_14": ("ViT-L-14", "laion2b_s32b_b82k"),
}

DATASET_INDEX_MAP: dict[str, str] = {
    "fashioniq_shirt": "gallery_index.csv",
    "cirr_50k": "cirr_50k_index.csv",
    "cirr_val": "cirr_val_index.csv",
}


class GalleryDataset(Dataset):
    """Simple image dataset reading gallery paths and applying CLIP preprocess."""

    def __init__(self, image_paths: list[Path], preprocess) -> None:
        self.image_paths = image_paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.image_paths[idx]) as img:
            return self.preprocess(img.convert("RGB"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CLIP embeddings and build FAISS index.")
    parser.add_argument("--dataset", choices=list(DATASET_INDEX_MAP.keys()), default="cirr_50k")
    parser.add_argument("--backbone", choices=list(BACKBONES.keys()), default="vit_b_32")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    model_name, pretrained_tag = BACKBONES[args.backbone]
    index_csv = ARTIFACTS_DIR / DATASET_INDEX_MAP[args.dataset]
    if not index_csv.is_file():
        raise FileNotFoundError(f"Gallery index not found: {index_csv}")

    gallery_df = pd.read_csv(index_csv)
    image_paths = [PROJECT_ROOT / p for p in gallery_df["image_path"]]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading OpenCLIP {model_name} ({pretrained_tag}) on {device} for {args.dataset} ({len(image_paths)} images)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained_tag, device=device
    )
    model.eval()

    dataset = GalleryDataset(image_paths, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    # Warmup pass so CUDA kernels are initialized before timing
    if device == "cuda":
        dummy = torch.zeros((1, 3, 224, 224), device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model.encode_image(dummy)
        torch.cuda.synchronize()

    all_embeddings: list[np.ndarray] = []
    t_start = time.perf_counter()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting {args.dataset} ({args.backbone})"):
            batch = batch.to(device, non_blocking=True)
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = model.encode_image(batch)
            else:
                feats = model.encode_image(batch)
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embeddings.append(feats.cpu().numpy().astype(np.float32))
    if device == "cuda":
        torch.cuda.synchronize()
    total_time_s = time.perf_counter() - t_start

    embeddings = np.concatenate(all_embeddings, axis=0)
    assert len(embeddings) == len(gallery_df), f"Row mismatch: {len(embeddings)} vs {len(gallery_df)}"
    assert not np.isnan(embeddings).any(), "NaN values detected in embeddings!"
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"Norm deviation: min={norms.min()}, max={norms.max()}"

    if args.dataset == "fashioniq_shirt" and args.backbone == "vit_b_32":
        emb_path = ARTIFACTS_DIR / "gallery_embeddings.npy"
        faiss_path = ARTIFACTS_DIR / "fashioniq_shirt_vit_b_32.faiss"
        stats_path = ARTIFACTS_DIR / "timing_stats.json"
    else:
        emb_path = ARTIFACTS_DIR / f"{args.dataset}_{args.backbone}_embeddings.npy"
        faiss_path = ARTIFACTS_DIR / f"{args.dataset}_{args.backbone}.faiss"
        stats_path = ARTIFACTS_DIR / f"{args.dataset}_{args.backbone}_timing_stats.json"

    np.save(emb_path, embeddings)

    faiss_build_s = None
    if HAS_FAISS:
        t_f0 = time.perf_counter()
        vidx = VectorSearchIndex(embeddings, backend="faiss")
        vidx.save_faiss(str(faiss_path))
        faiss_build_s = round(time.perf_counter() - t_f0, 4)
        print(f"Saved FAISS IndexFlatIP to {faiss_path} in {faiss_build_s:.3f}s")

    stats = {
        "dataset": args.dataset,
        "backbone": args.backbone,
        "model_name": model_name,
        "pretrained": pretrained_tag,
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "num_gallery_images": int(len(gallery_df)),
        "embedding_dim": int(embeddings.shape[1]),
        "gallery_extraction_time_s": round(total_time_s, 4),
        "gallery_ms_per_image": round((total_time_s * 1000.0) / len(gallery_df), 4),
        "faiss_index_build_s": faiss_build_s,
    }
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"Saved {embeddings.shape} embeddings to {emb_path} in {total_time_s:.2f}s "
        f"({stats['gallery_ms_per_image']:.2f} ms/image). Norms: [{norms.min():.5f}, {norms.max():.5f}]"
    )


if __name__ == "__main__":
    main()
