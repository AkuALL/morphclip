"""Unit tests for src/asset_store.py."""

from __future__ import annotations

import base64
import io
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from asset_store import ThumbnailStore, resolve_catalog_assets  # noqa: E402


def _make_jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    im = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _create_test_sqlite(db_path: Path, count: int = 4) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE thumbs (gallery_idx INTEGER PRIMARY KEY, jpeg BLOB NOT NULL);")
        conn.execute("CREATE TABLE samples (image_id TEXT PRIMARY KEY, jpeg BLOB NOT NULL);")
        for i in range(count):
            conn.execute(
                "INSERT INTO thumbs (gallery_idx, jpeg) VALUES (?, ?)",
                (i, _make_jpeg_bytes((i * 40, 80, 160), (400, 300))),
            )
        conn.execute(
            "INSERT INTO samples (image_id, jpeg) VALUES (?, ?)",
            ("sample-0", _make_jpeg_bytes((200, 10, 10), (512, 384))),
        )
        conn.commit()
    finally:
        conn.close()


def test_thumbnail_store_sqlite_single_and_unified_slices(tmp_path: Path) -> None:
    db_a = tmp_path / "a.sqlite"
    db_b = tmp_path / "b.sqlite"
    _create_test_sqlite(db_a, count=3)
    _create_test_sqlite(db_b, count=2)

    idx_to_rel = {i: f"missing/{i}.jpg" for i in range(5)}
    store = ThumbnailStore(
        project_root=tmp_path,
        idx_to_relpath=idx_to_rel,
        sqlite_slices=[(0, 3, db_a), (3, 5, db_b)],
    )
    try:
        uri_0 = store.get_thumb_data_uri(0)
        uri_4 = store.get_thumb_data_uri(4)
        assert uri_0.startswith("data:image/jpeg;base64,")
        assert uri_4.startswith("data:image/jpeg;base64,")
        raw_4 = base64.b64decode(uri_4.split(",", 1)[1])
        with Image.open(io.BytesIO(raw_4)) as im:
            assert im.size == (400, 300)

        sample_im = store.get_sample_pil("sample-0", 0)
        assert sample_im.size == (512, 384)

        fallback_im = store.get_sample_pil("unknown-id", 4)
        assert fallback_im.size == (400, 300)
    finally:
        store.close()


def test_thumbnail_store_local_disk_fallback(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    local_img = img_dir / "item.png"
    Image.new("RGB", (120, 120), color=(30, 180, 90)).save(local_img)

    store = ThumbnailStore(
        project_root=tmp_path,
        idx_to_relpath={0: "images/item.png"},
    )
    try:
        assert store.has_local_files()
        uri = store.get_thumb_data_uri(0, compact=True)
        raw = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as im:
            assert im.size == (260, 195)
        pil_im = store.get_sample_pil(None, 0)
        assert pil_im.size == (120, 120)
    finally:
        store.close()


def test_thumbnail_store_thread_safety(tmp_path: Path) -> None:
    db_path = tmp_path / "threads.sqlite"
    _create_test_sqlite(db_path, count=10)
    store = ThumbnailStore(
        project_root=tmp_path,
        idx_to_relpath={i: f"missing/{i}.jpg" for i in range(10)},
        sqlite_path=db_path,
    )
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(store.get_thumb_data_uri, list(range(10)) * 3))
        assert len(results) == 30
        assert all(r.startswith("data:image/jpeg;base64,") for r in results)
    finally:
        store.close()


def test_resolve_catalog_assets_uses_local_files(tmp_path: Path) -> None:
    emb_path = tmp_path / "emb.npy"
    emb_path.write_bytes(b"numpy")
    thumbs_path = tmp_path / "thumbs.sqlite"
    thumbs_path.write_bytes(b"sqlite")

    resolved_emb, resolved_thumbs = resolve_catalog_assets(
        catalog_key="cirr_50k",
        emb_local=emb_path,
        thumbs_local_candidates=[tmp_path / "missing.sqlite", thumbs_path],
        sample_image_local=None,
        assets_repo="someone/nonexistent",
    )
    assert resolved_emb == emb_path
    assert resolved_thumbs == thumbs_path
