"""Prepare FashionIQ 'shirt' validation gallery index and leak-free sampled queries."""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FASHIONIQ_DIR = PROJECT_ROOT / "data" / "fashioniq"
IMAGES_DIR = FASHIONIQ_DIR / "images"
SPLIT_PATH = FASHIONIQ_DIR / "image_splits" / "split.shirt.val.json"
CAP_PATH = FASHIONIQ_DIR / "captions" / "cap.shirt.val.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def find_image_path(image_id: str) -> Path | None:
    """Return the first existing image path for a FashionIQ image ID."""
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = IMAGES_DIR / f"{image_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def is_valid_image(path: Path) -> bool:
    """Verify an image file can be opened and decoded as RGB."""
    try:
        with Image.open(path) as img:
            img.convert("RGB")
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def build_gallery_index(split_ids: list[str]) -> pd.DataFrame:
    """Validate all split images on disk and return the gallery DataFrame."""
    records: list[dict[str, object]] = []
    missing_count = 0
    corrupt_count = 0

    for image_id in tqdm(split_ids, desc="Validating shirt val gallery"):
        img_path = find_image_path(image_id)
        if img_path is None:
            missing_count += 1
            continue
        if not is_valid_image(img_path):
            corrupt_count += 1
            continue
        records.append(
            {
                "gallery_idx": len(records),
                "image_id": image_id,
                "image_path": img_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    print(
        f"Gallery validation complete: {len(records)} valid | "
        f"{missing_count} missing | {corrupt_count} corrupt (out of {len(split_ids)})"
    )
    return pd.DataFrame(records)


def format_modification_text(captions: list[str]) -> str:
    """Combine FashionIQ's two relative captions into a clean modification string."""
    cleaned = [c.strip().rstrip(".") for c in captions if c and c.strip()]
    if len(cleaned) >= 2:
        return f"{cleaned[0]}; {cleaned[1]}"
    return cleaned[0] if cleaned else ""


def is_clear_caption_pair(captions: list[str]) -> bool:
    """Prefer concrete, informative modification captions over vague/empty ones."""
    if len(captions) < 2:
        return False
    c1, c2 = captions[0].strip(), captions[1].strip()
    if len(c1) < 8 or len(c2) < 8:
        return False
    bad_phrases = ("nothing", "no change", "same", "cannot tell", "can't tell")
    combined_lower = f"{c1} {c2}".lower()
    return not any(p in combined_lower for p in bad_phrases)


def render_reference_contact_sheet(
    sampled: list[dict[str, str]],
    gallery_map: dict[str, Path],
    out_path: Path,
) -> None:
    """Render a 6x5 contact sheet of ONLY reference images (zero target leakage)."""
    rows, cols = 6, 5
    fig, axes = plt.subplots(rows, cols, figsize=(18, 22))
    fig.patch.set_facecolor("white")

    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx >= len(sampled):
            continue
        item = sampled[idx]
        img_path = gallery_map[item["reference_image"]]
        with Image.open(img_path) as img:
            ax.imshow(img.convert("RGB"))
        mod_short = item["modification_text"]
        if len(mod_short) > 58:
            mod_short = mod_short[:55] + "..."
        ax.set_title(
            f"{item['query_id']} ({item['reference_image']})\nMod: {mod_short}",
            fontsize=8.5,
            pad=4,
        )

    fig.suptitle(
        "FashionIQ Shirt Validation — 30 Sampled Reference Images Only (No Targets Shown)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.988])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_ids: list[str] = json.load(f)
    with CAP_PATH.open("r", encoding="utf-8") as f:
        cap_entries: list[dict[str, object]] = json.load(f)

    # Deduplicate split_ids while preserving order
    split_ids = list(dict.fromkeys(split_ids))
    gallery_df = build_gallery_index(split_ids)
    gallery_csv_path = ARTIFACTS_DIR / "gallery_index.csv"
    gallery_df.to_csv(gallery_csv_path, index=False)
    print(f"Saved gallery index to {gallery_csv_path}")

    gallery_map: dict[str, Path] = {
        row["image_id"]: PROJECT_ROOT / row["image_path"]
        for _, row in gallery_df.iterrows()
    }

    # Filter cap entries where both candidate and target exist in gallery and differ
    valid_entries = [
        entry
        for entry in cap_entries
        if entry["candidate"] in gallery_map
        and entry["target"] in gallery_map
        and entry["candidate"] != entry["target"]
        and is_clear_caption_pair(entry.get("captions", []))
    ]
    print(
        f"Eligible query pairs with clear captions in gallery: "
        f"{len(valid_entries)} / {len(cap_entries)}"
    )

    # Deterministically sample 30 queries with distinct reference images
    rng = random.Random(42)
    shuffled = valid_entries.copy()
    rng.shuffle(shuffled)

    sampled_raw: list[dict[str, object]] = []
    seen_refs: set[str] = set()
    for entry in shuffled:
        cand = str(entry["candidate"])
        if cand in seen_refs:
            continue
        seen_refs.add(cand)
        sampled_raw.append(entry)
        if len(sampled_raw) == 30:
            break

    sampled_meta: list[dict[str, str]] = []
    for i, entry in enumerate(sampled_raw, start=1):
        sampled_meta.append(
            {
                "query_id": f"Q{i:03d}",
                "reference_image": str(entry["candidate"]),
                "modification_text": format_modification_text(entry["captions"]),
                "target_image": str(entry["target"]),
            }
        )

    meta_path = ARTIFACTS_DIR / "sampled_queries_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(sampled_meta, f, indent=2)

    contact_sheet_path = ARTIFACTS_DIR / "reference_contact_sheet.png"
    render_reference_contact_sheet(sampled_meta, gallery_map, contact_sheet_path)
    print(f"Saved reference-only contact sheet to {contact_sheet_path}")

    print("\n--- 30 Sampled Queries (Reference + Modification Only, NO Targets) ---")
    for item in sampled_meta:
        print(
            f"{item['query_id']} | ref={item['reference_image']} | "
            f"mod={item['modification_text']}"
        )


if __name__ == "__main__":
    main()
