"""Thumbnail & embedding asset store supporting both local files and SQLite packs on HF Hub."""

from __future__ import annotations

import base64
import io
import os
import sqlite3
import threading
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import hf_hub_download  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

FASHION_SAMPLES = [
    {
        "label": "Yellow Graphic T-Shirt",
        "image_id": "B002AH1PSC",
        "default_prompt": "Make it a black t-shirt with a green and white logo",
        "domain": "fashion",
    },
    {
        "label": "Red Striped Dress Shirt with Tie",
        "image_id": "B008K644U8",
        "default_prompt": "Change to a green, black, and grey plaid shirt with a navy tie",
        "domain": "fashion",
    },
    {
        "label": "Peach Palm Tree Hawaiian Shirt",
        "image_id": "B00EFZ786K",
        "default_prompt": "Make it blue with white palm trees",
        "domain": "fashion",
    },
    {
        "label": "Black Short-Sleeve Work Shirt",
        "image_id": "B006SHCSEU",
        "default_prompt": "Make it a casual blue t-shirt with a logo",
        "domain": "fashion",
    },
    {
        "label": "Blue Long-Sleeve Henley",
        "image_id": "B007Y2VXGW",
        "default_prompt": "Make it darker blue with short sleeves and no collar",
        "domain": "fashion",
    },
]

CIRR_SAMPLES = [
    {
        "label": "Silverback Gorilla Standing",
        "image_id": "dev-327-3-img1",
        "default_prompt": "Make him sit with his mouth open looking to the right",
        "domain": "real_life",
    },
    {
        "label": "Grey Shaggy Dog on Couch",
        "image_id": "dev-37-0-img0",
        "default_prompt": "Show the dog sitting in the snow instead of on top of a person on a couch.",
        "domain": "real_life",
    },
    {
        "label": "Blue Jay on Autumn Leaves",
        "image_id": "dev-366-2-img0",
        "default_prompt": "Zoom out and have the bird facing the camera a little more.",
        "domain": "real_life",
    },
    {
        "label": "Three Vintage Glass Bottles",
        "image_id": "dev-1028-1-img1",
        "default_prompt": "Increase the number of bottles to 10",
        "domain": "real_life",
    },
    {
        "label": "Border Terrier Dog (White Background)",
        "image_id": "dev-274-3-img0",
        "default_prompt": "Tilt the dog's head.",
        "domain": "real_life",
    },
    {
        "label": "Rainbow Lorikeet on Branch",
        "image_id": "dev-351-1-img1",
        "default_prompt": "Change the angle and add foliage in the background.",
        "domain": "real_life",
    },
    {
        "label": "Dior Cologne Bottle & Box",
        "image_id": "dev-897-2-img0",
        "default_prompt": "Show the different shapes of containers lined up.",
        "domain": "real_life",
    },
    {
        "label": "Husky Sled Team in Snow",
        "image_id": "dev-537-2-img0",
        "default_prompt": "Add mountains in the background and change the number of dogs to nine",
        "domain": "real_life",
    },
]

CURATED_SAMPLES = CIRR_SAMPLES + FASHION_SAMPLES

CATALOG_REMOTE_FILES: dict[str, dict[str, str]] = {
    "cirr_50k": {
        "emb": "cirr_50k_vit_b_32_embeddings.npy",
        "thumbs": "cirr_50k_thumbs.sqlite",
    },
    "fashioniq_shirt": {
        "emb": "gallery_embeddings.npy",
        "thumbs": "fashioniq_thumbs.sqlite",
    },
}


class ThumbnailStore:
    """Thread-safe image reader serving local files when available or SQLite JPEG packs.

    Supports both single-catalog stores and unified multi-source stores via
    contiguous ``(start_idx, end_idx, sqlite_path, local_offset)`` slices.
    """

    def __init__(
        self,
        project_root: Path,
        idx_to_relpath: dict[int, str],
        sqlite_path: Path | None = None,
        prefer_local: bool = True,
        sqlite_slices: list[tuple[int, int, Path]] | None = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.idx_to_relpath = idx_to_relpath
        self.sqlite_path = Path(sqlite_path) if sqlite_path is not None else None
        self.prefer_local = prefer_local
        if sqlite_slices is not None:
            self._slices = [(int(s), int(e), Path(p)) for s, e, p in sqlite_slices]
        elif self.sqlite_path is not None:
            self._slices = [(0, len(idx_to_relpath), self.sqlite_path)]
        else:
            self._slices = []
        self._local = threading.local()

    def _get_conn(self, db_path: Path) -> sqlite3.Connection | None:
        if not db_path.is_file():
            return None
        conns: dict[Path, sqlite3.Connection] | None = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        if db_path not in conns:
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            conns[db_path] = sqlite3.connect(uri, uri=True)
        return conns[db_path]

    def _resolve_slice(self, gallery_idx: int) -> tuple[Path, int] | None:
        g_idx = int(gallery_idx)
        for start, end, db_path in self._slices:
            if start <= g_idx < end:
                return db_path, g_idx - start
        return None

    def has_local_files(self) -> bool:
        """Return True if at least one catalog image file exists on disk."""
        for rel in self.idx_to_relpath.values():
            return (self.project_root / rel).is_file()
        return False

    def _local_file(self, gallery_idx: int) -> Path | None:
        if not self.prefer_local:
            return None
        rel = self.idx_to_relpath.get(int(gallery_idx))
        if not rel:
            return None
        candidate = self.project_root / rel
        return candidate if candidate.is_file() else None

    def get_thumb_data_uri(self, gallery_idx: int, compact: bool = False) -> str:
        """Return a JPEG data URI for a gallery item."""
        local_path = self._local_file(gallery_idx)
        if local_path is not None:
            size = (260, 195) if compact else (400, 300)
            with Image.open(local_path) as im:
                cropped = ImageOps.fit(im.convert("RGB"), size, method=Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                cropped.save(buf, format="JPEG", quality=86)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        resolved = self._resolve_slice(gallery_idx)
        if resolved is not None:
            db_path, local_idx = resolved
            conn = self._get_conn(db_path)
            if conn is not None:
                row = conn.execute(
                    "SELECT jpeg FROM thumbs WHERE gallery_idx = ?",
                    (local_idx,),
                ).fetchone()
                if row is not None:
                    blob = bytes(row[0])
                    return "data:image/jpeg;base64," + base64.b64encode(blob).decode("ascii")

        raise FileNotFoundError(
            f"Thumbnail not found for gallery_idx={gallery_idx} "
            f"(local file missing and slices={self._slices})."
        )

    def get_sample_pil(self, image_id: str | None, gallery_idx: int) -> Image.Image:
        """Load a reference image as RGB PIL from local disk or the SQLite pack."""
        local_path = self._local_file(gallery_idx)
        if local_path is not None:
            with Image.open(local_path) as im:
                return im.convert("RGB")

        resolved = self._resolve_slice(gallery_idx)
        if resolved is not None:
            db_path, local_idx = resolved
            conn = self._get_conn(db_path)
            if conn is not None:
                if image_id:
                    row = conn.execute(
                        "SELECT jpeg FROM samples WHERE image_id = ?",
                        (str(image_id),),
                    ).fetchone()
                    if row is not None:
                        with Image.open(io.BytesIO(bytes(row[0]))) as im:
                            return im.convert("RGB")

                row = conn.execute(
                    "SELECT jpeg FROM thumbs WHERE gallery_idx = ?",
                    (local_idx,),
                ).fetchone()
                if row is not None:
                    with Image.open(io.BytesIO(bytes(row[0]))) as im:
                        return im.convert("RGB")

        raise FileNotFoundError(
            f"Sample image not found for image_id={image_id!r}, gallery_idx={gallery_idx} "
            f"(local file missing and slices={self._slices})."
        )

    def close(self) -> None:
        conns: dict[Path, sqlite3.Connection] | None = getattr(self._local, "conns", None)
        if conns is not None:
            for conn in conns.values():
                conn.close()
            conns.clear()


def resolve_catalog_assets(
    catalog_key: str,
    emb_local: Path,
    thumbs_local_candidates: list[Path],
    sample_image_local: Path | None,
    assets_repo: str | None,
) -> tuple[Path, Path | None]:
    """Resolve local or Hugging Face Dataset Hub paths for embeddings and thumbnail SQLite."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    remote_cfg = CATALOG_REMOTE_FILES[catalog_key]

    if emb_local.is_file():
        emb_path = emb_local
    elif assets_repo:
        emb_path = Path(
            hf_hub_download(
                repo_id=assets_repo,
                filename=remote_cfg["emb"],
                repo_type="dataset",
            )
        )
    else:
        raise FileNotFoundError(
            f"Missing embeddings file {emb_local} and MORPHCLIP_ASSETS_REPO is not configured."
        )

    thumbs_path: Path | None = None
    for candidate in thumbs_local_candidates:
        if candidate.is_file():
            thumbs_path = candidate
            break

    has_local_images = sample_image_local is not None and sample_image_local.is_file()
    if thumbs_path is None and not has_local_images and assets_repo:
        thumbs_path = Path(
            hf_hub_download(
                repo_id=assets_repo,
                filename=remote_cfg["thumbs"],
                repo_type="dataset",
            )
        )

    return emb_path, thumbs_path
