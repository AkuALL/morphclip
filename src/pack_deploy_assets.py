"""Pack gallery thumbnails & curated sample images into SQLite databases for cloud deployment."""

from __future__ import annotations

import argparse
import io
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from asset_store import CIRR_SAMPLES, FASHION_SAMPLES  # noqa: E402

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEPLOY_ASSETS_DIR = PROJECT_ROOT / "deploy_assets"

CATALOG_SPECS = {
    "cirr_50k": {
        "index_csv": ARTIFACTS_DIR / "cirr_50k_index.csv",
        "out_sqlite": DEPLOY_ASSETS_DIR / "cirr_50k_thumbs.sqlite",
        "samples": CIRR_SAMPLES,
    },
    "fashioniq_shirt": {
        "index_csv": ARTIFACTS_DIR / "gallery_index.csv",
        "out_sqlite": DEPLOY_ASSETS_DIR / "fashioniq_thumbs.sqlite",
        "samples": FASHION_SAMPLES,
    },
}


def _encode_thumb(task: tuple[int, str, int]) -> tuple[int, bytes]:
    gallery_idx, rel_path, quality = task
    img_path = PROJECT_ROOT / rel_path
    with Image.open(img_path) as im:
        cropped = ImageOps.fit(im.convert("RGB"), (400, 300), method=Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=quality, optimize=True)
    return gallery_idx, buf.getvalue()


def _encode_sample(rel_path: str) -> bytes:
    img_path = PROJECT_ROOT / rel_path
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90, optimize=True)
    return buf.getvalue()


def pack_catalog(
    catalog_key: str,
    workers: int = 8,
    quality: int = 82,
    force: bool = False,
) -> Path:
    spec = CATALOG_SPECS[catalog_key]
    index_csv: Path = spec["index_csv"]
    out_sqlite: Path = spec["out_sqlite"]
    samples: list[dict[str, str]] = spec["samples"]

    if out_sqlite.is_file() and not force:
        size_mb = out_sqlite.stat().st_size / (1024 * 1024)
        print(f"[{catalog_key}] Skipping existing {out_sqlite} ({size_mb:.2f} MB). Use --force to rebuild.")
        return out_sqlite

    df = pd.read_csv(index_csv)
    DEPLOY_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_sqlite = out_sqlite.with_suffix(".sqlite.tmp")
    if tmp_sqlite.exists():
        tmp_sqlite.unlink()

    conn = sqlite3.connect(tmp_sqlite)
    try:
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA journal_mode = MEMORY;")
        conn.execute("CREATE TABLE thumbs (gallery_idx INTEGER PRIMARY KEY, jpeg BLOB NOT NULL);")
        conn.execute("CREATE TABLE samples (image_id TEXT PRIMARY KEY, jpeg BLOB NOT NULL);")
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")

        tasks = [
            (int(row["gallery_idx"]), str(row["image_path"]), quality)
            for _, row in df.iterrows()
        ]
        batch: list[tuple[int, bytes]] = []
        total_written = 0

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item in tqdm(
                pool.map(_encode_thumb, tasks, chunksize=64),
                total=len(tasks),
                desc=f"Packing {catalog_key}",
            ):
                batch.append(item)
                if len(batch) >= 1000:
                    conn.executemany("INSERT INTO thumbs (gallery_idx, jpeg) VALUES (?, ?)", batch)
                    total_written += len(batch)
                    batch.clear()

        if batch:
            conn.executemany("INSERT INTO thumbs (gallery_idx, jpeg) VALUES (?, ?)", batch)
            total_written += len(batch)
            batch.clear()

        id_to_rel = dict(zip(df["image_id"], df["image_path"]))
        sample_rows: list[tuple[str, bytes]] = []
        for sample in samples:
            img_id = sample["image_id"]
            if img_id in id_to_rel:
                sample_rows.append((img_id, _encode_sample(str(id_to_rel[img_id]))))
        conn.executemany("INSERT INTO samples (image_id, jpeg) VALUES (?, ?)", sample_rows)

        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [
                ("catalog_key", catalog_key),
                ("thumb_count", str(total_written)),
                ("sample_count", str(len(sample_rows))),
                ("thumb_size", "400x300"),
                ("jpeg_quality", str(quality)),
            ],
        )
        conn.commit()
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.commit()
    finally:
        conn.close()

    if total_written != len(df):
        raise RuntimeError(f"[{catalog_key}] Expected {len(df)} thumbnails, wrote {total_written}")

    tmp_sqlite.replace(out_sqlite)
    size_mb = out_sqlite.stat().st_size / (1024 * 1024)
    print(
        f"[{catalog_key}] Built {out_sqlite.name}: {total_written:,} thumbs, "
        f"{len(sample_rows)} samples, {size_mb:.2f} MB"
    )
    return out_sqlite


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack MorphCLIP thumbnails into SQLite files.")
    parser.add_argument(
        "--catalog",
        choices=["all", "cirr_50k", "fashioniq_shirt"],
        default="all",
        help="Which catalog to pack (default: all).",
    )
    parser.add_argument("--workers", type=int, default=8, help="Thread worker count.")
    parser.add_argument("--quality", type=int, default=82, help="JPEG quality (1-95).")
    parser.add_argument("--force", action="store_true", help="Rebuild existing SQLite files.")
    args = parser.parse_args()

    targets = ["fashioniq_shirt", "cirr_50k"] if args.catalog == "all" else [args.catalog]
    for key in targets:
        pack_catalog(key, workers=args.workers, quality=args.quality, force=args.force)


if __name__ == "__main__":
    main()
