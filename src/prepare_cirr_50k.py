"""Download & prepare CIRR + COCO distractors = 50,000 real-life image gallery.

Gallery rows in `artifacts/cirr_50k_index.csv` are strictly ordered as:
  1. CIRR validation split (~2,297 images)  -> standard CIRR val benchmark
  2. Remaining CIRR splits (~19,255 images) -> CIRR full (~21.5K)
  3. COCO test2017 distractors (~28,448)    -> 50,000 total real-life gallery

This contiguous layout allows extracting CLIP embeddings ONCE for all 50,000 images
and running exact scaling experiments at 2.3K -> 21.5K -> 50K by slicing prefixes.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import zipfile
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CIRR_DIR = DATA_DIR / "cirr"
COCO_DIR = DATA_DIR / "coco_distractors"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CIRR_URL = "https://huggingface.co/datasets/Physicsmile/WISER/resolve/main/CIRR.zip"
COCO_TEST2017_URL = "http://images.cocodataset.org/zips/test2017.zip"
TARGET_TOTAL_IMAGES = 50_000


def is_valid_image_file(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def is_valid_image_bytes(raw: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def download_and_extract_cirr() -> Path:
    """Download CIRR.zip from Physicsmile/WISER via direct resumable HTTP and extract to data/cirr/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Check if already extracted
    existing_caps = list(CIRR_DIR.rglob("cap.rc2.val.json"))
    if existing_caps:
        print(f"CIRR already extracted under {CIRR_DIR} (found {existing_caps[0]})", flush=True)
        return CIRR_DIR

    zip_path = DATA_DIR / "CIRR.zip"
    download_file_resumable(CIRR_URL, zip_path)
    print(f"Extracting {zip_path} to {CIRR_DIR}...", flush=True)
    CIRR_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(CIRR_DIR)
    print("CIRR extraction complete.", flush=True)
    return CIRR_DIR


def _resolve_cirr_image(cirr_root: Path, rel_path: str) -> Path | None:
    """Resolve CIRR image_splits relative path (e.g. './dev/dev-0-0-img0.png')."""
    cleaned = rel_path.lstrip("./").lstrip("/")
    candidates = [
        cirr_root / cleaned,
        cirr_root / "CIRR" / cleaned,
        cirr_root / "images" / cleaned,
        cirr_root / "CIRR" / "images" / cleaned,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_cirr_splits(cirr_root: Path) -> tuple[dict[str, Path], dict[str, Path], Path]:
    """Load CIRR val split and remaining splits (train + test1), returning validated maps."""
    val_split_files = list(cirr_root.rglob("split.rc2.val.json"))
    if not val_split_files:
        raise FileNotFoundError(f"Could not find split.rc2.val.json under {cirr_root}")
    val_split_path = val_split_files[0]
    splits_dir = val_split_path.parent
    cap_val_files = list(cirr_root.rglob("cap.rc2.val.json"))
    if not cap_val_files:
        raise FileNotFoundError(f"Could not find cap.rc2.val.json under {cirr_root}")
    cap_val_path = cap_val_files[0]

    # Locate the directory that actually holds dev/, train/, test1/ image folders
    img_base = splits_dir.parent
    for cand_base in (splits_dir.parent.parent, splits_dir.parent, cirr_root, cirr_root / "CIRR"):
        if (cand_base / "dev").is_dir() or (cand_base / "images" / "dev").is_dir():
            img_base = cand_base
            break

    with val_split_path.open("r", encoding="utf-8") as f:
        val_raw: dict[str, str] = json.load(f)

    val_map: dict[str, Path] = {}
    for img_id, rel in tqdm(val_raw.items(), desc="Validating CIRR val images"):
        resolved = _resolve_cirr_image(img_base, rel) or _resolve_cirr_image(cirr_root, rel)
        if resolved is not None and is_valid_image_file(resolved):
            val_map[img_id] = resolved

    other_map: dict[str, Path] = {}
    for split_name in ("split.rc2.train.json", "split.rc2.test1.json"):
        sp = splits_dir / split_name
        if not sp.is_file():
            continue
        with sp.open("r", encoding="utf-8") as f:
            raw_split: dict[str, str] = json.load(f)
        for img_id, rel in tqdm(raw_split.items(), desc=f"Validating {split_name}"):
            if img_id in val_map or img_id in other_map:
                continue
            resolved = _resolve_cirr_image(img_base, rel) or _resolve_cirr_image(cirr_root, rel)
            if resolved is not None and is_valid_image_file(resolved):
                other_map[img_id] = resolved

    print(f"CIRR validated: val={len(val_map)} | other={len(other_map)} | total={len(val_map) + len(other_map)}")
    return val_map, other_map, cap_val_path


def download_file_resumable(url: str, dest: Path) -> Path:
    """Stream-download a large file with HTTP Range resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {}
    existing_size = dest.stat().st_size if dest.is_file() else 0

    head = requests.head(url, allow_redirects=True, timeout=30)
    total_size = int(head.headers.get("content-length", 0))
    if total_size > 0 and existing_size == total_size:
        print(f"Already downloaded: {dest} ({total_size / 1e9:.2f} GB)")
        return dest

    if existing_size > 0 and head.headers.get("accept-ranges") == "bytes":
        headers["Range"] = f"bytes={existing_size}-"
        mode = "ab"
    else:
        existing_size = 0
        mode = "wb"

    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        downloaded = existing_size
        last_log = existing_size
        with dest.open(mode) as f:
            for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded - last_log >= 250 * 1024 * 1024 or (
                        total_size > 0 and downloaded >= total_size
                    ):
                        pct = (downloaded / total_size * 100.0) if total_size else 0.0
                        print(
                            f"[{dest.name}] {downloaded / 1e9:.2f} / {total_size / 1e9:.2f} GB ({pct:.1f}%)",
                            flush=True,
                        )
                        last_log = downloaded
    return dest


def prepare_coco_distractors(num_needed: int, seed: int = 42, delete_zip: bool = True) -> list[tuple[str, Path]]:
    """Extract exactly `num_needed` valid COCO test2017 distractor images."""
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(COCO_DIR.glob("*.jpg"))
    if len(existing) >= num_needed:
        print(f"Reusing {num_needed} existing COCO distractors in {COCO_DIR}")
        selected = existing[:num_needed]
        return [(f"coco_{p.stem}", p) for p in selected]

    zip_path = DATA_DIR / "test2017.zip"
    download_file_resumable(COCO_TEST2017_URL, zip_path)

    extracted: list[tuple[str, Path]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        jpg_members = sorted(m for m in zf.namelist() if m.lower().endswith(".jpg"))
        rng = random.Random(seed)
        rng.shuffle(jpg_members)

        pbar = tqdm(total=num_needed, desc=f"Extracting {num_needed} COCO distractors")
        for member in jpg_members:
            if len(extracted) >= num_needed:
                break
            fname = Path(member).name
            out_path = COCO_DIR / fname
            if out_path.is_file():
                extracted.append((f"coco_{out_path.stem}", out_path))
                pbar.update(1)
                continue
            raw = zf.read(member)
            if not is_valid_image_bytes(raw):
                continue
            out_path.write_bytes(raw)
            extracted.append((f"coco_{out_path.stem}", out_path))
            pbar.update(1)
        pbar.close()

    if delete_zip and zip_path.is_file():
        print(f"Removing {zip_path} to free disk space...")
        zip_path.unlink()

    return extracted


def sample_cirr_queries(
    cap_val_path: Path,
    val_map: dict[str, Path],
    num_queries: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically sample CIRR validation queries with valid target and 6-image subset."""
    with cap_val_path.open("r", encoding="utf-8") as f:
        entries: list[dict[str, object]] = json.load(f)

    valid = []
    for e in entries:
        ref = str(e["reference"])
        tgt = str(e["target_hard"])
        cap = str(e.get("caption", "")).strip()
        members = [str(m) for m in e.get("img_set", {}).get("members", [])]
        if (
            ref in val_map
            and tgt in val_map
            and ref != tgt
            and len(cap) >= 8
            and tgt in members
            and all(m in val_map for m in members)
        ):
            valid.append(e)

    rng = random.Random(seed)
    rng.shuffle(valid)
    chosen = valid[:num_queries]

    rows = []
    for i, e in enumerate(chosen, start=1):
        members = [str(m) for m in e["img_set"]["members"]]
        rows.append(
            {
                "query_id": f"CIRR_{i:04d}",
                "pairid": int(e["pairid"]),
                "reference_image": str(e["reference"]),
                "modification_text": str(e["caption"]).strip(),
                "target_image": str(e["target_hard"]),
                "subset_members": ";".join(members),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CIRR + COCO 50K real-life dataset.")
    parser.add_argument("--target-total", type=int, default=TARGET_TOTAL_IMAGES)
    parser.add_argument("--num-queries", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-coco-zip", action="store_true")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cirr_root = download_and_extract_cirr()
    val_map, other_map, cap_val_path = load_cirr_splits(cirr_root)

    cirr_total = len(val_map) + len(other_map)
    num_coco_needed = max(0, args.target_total - cirr_total)
    print(f"Need {num_coco_needed} COCO distractors to reach {args.target_total} total images.")

    coco_items = (
        prepare_coco_distractors(num_coco_needed, seed=args.seed, delete_zip=not args.keep_coco_zip)
        if num_coco_needed > 0
        else []
    )

    records: list[dict[str, object]] = []
    for img_id, path in val_map.items():
        records.append(
            {
                "gallery_idx": len(records),
                "image_id": img_id,
                "image_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "source": "cirr_val",
            }
        )
    n_val = len(records)

    for img_id, path in other_map.items():
        records.append(
            {
                "gallery_idx": len(records),
                "image_id": img_id,
                "image_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "source": "cirr_other",
            }
        )
    n_cirr_full = len(records)

    for img_id, path in coco_items:
        records.append(
            {
                "gallery_idx": len(records),
                "image_id": img_id,
                "image_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "source": "coco_distractor",
            }
        )

    full_df = pd.DataFrame(records)
    full_df.to_csv(ARTIFACTS_DIR / "cirr_50k_index.csv", index=False)
    full_df.iloc[:n_val].to_csv(ARTIFACTS_DIR / "cirr_val_index.csv", index=False)
    full_df.iloc[:n_cirr_full].to_csv(ARTIFACTS_DIR / "cirr_full_index.csv", index=False)

    meta = {
        "n_cirr_val": n_val,
        "n_cirr_full": n_cirr_full,
        "n_total": len(full_df),
        "n_coco_distractors": len(coco_items),
        "seed": args.seed,
    }
    with (ARTIFACTS_DIR / "cirr_50k_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    queries_df = sample_cirr_queries(cap_val_path, val_map, num_queries=args.num_queries, seed=args.seed)
    queries_path = DATA_DIR / "cirr_queries.csv"
    queries_df.to_csv(queries_path, index=False)

    print("\n=== CIRR + 50K Preparation Complete ===")
    print(json.dumps(meta, indent=2))
    print(f"Saved {len(queries_df)} validation queries to {queries_path}")


if __name__ == "__main__":
    main()
