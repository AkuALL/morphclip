"""Deploy MorphCLIP to Hugging Face Spaces (Docker SDK) with a companion Dataset repo for assets."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from dotenv import dotenv_values  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEPLOY_ASSETS_DIR = PROJECT_ROOT / "deploy_assets"

ASSET_FILES = [
    (ARTIFACTS_DIR / "gallery_embeddings.npy", "gallery_embeddings.npy"),
    (ARTIFACTS_DIR / "cirr_50k_vit_b_32_embeddings.npy", "cirr_50k_vit_b_32_embeddings.npy"),
    (DEPLOY_ASSETS_DIR / "fashioniq_thumbs.sqlite", "fashioniq_thumbs.sqlite"),
    (DEPLOY_ASSETS_DIR / "cirr_50k_thumbs.sqlite", "cirr_50k_thumbs.sqlite"),
]

SPACE_FILES = [
    ("Dockerfile", "Dockerfile"),
    ("requirements-space.txt", "requirements-space.txt"),
    (".dockerignore", ".dockerignore"),
    ("app.py", "app.py"),
    (".streamlit/config.toml", ".streamlit/config.toml"),
    ("src/asset_store.py", "src/asset_store.py"),
    ("src/caption_editor.py", "src/caption_editor.py"),
    ("src/retrieval_engine.py", "src/retrieval_engine.py"),
    ("artifacts/cirr_50k_index.csv", "artifacts/cirr_50k_index.csv"),
    ("artifacts/gallery_index.csv", "artifacts/gallery_index.csv"),
    ("artifacts/caption_cache_cirr.json", "artifacts/caption_cache_cirr.json"),
    ("artifacts/caption_cache_fashion.json", "artifacts/caption_cache_fashion.json"),
    ("deploy/hf_space/README.md", "README.md"),
]


def _stage_space_folder(stage_dir: Path) -> None:
    for src_rel, dst_rel in SPACE_FILES:
        src = PROJECT_ROOT / src_rel
        if not src.is_file():
            raise FileNotFoundError(f"Required Space file missing: {src}")
        dst = stage_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy MorphCLIP to Hugging Face Spaces.")
    parser.add_argument("--space-name", default="morphclip", help="Target HF Space name.")
    parser.add_argument(
        "--dataset-name",
        default="morphclip-assets",
        help="Companion HF Dataset repo name for embeddings and SQLite thumbnail packs.",
    )
    parser.add_argument("--private", action="store_true", help="Create private repos.")
    parser.add_argument(
        "--skip-assets",
        action="store_true",
        help="Skip uploading embeddings/SQLite files to the dataset repo.",
    )
    args = parser.parse_args()

    api = HfApi()
    try:
        user_info = api.whoami()
    except Exception as exc:  # noqa: BLE001
        print(
            "Hugging Face authentication required.\n"
            "1. Create a Write token at https://huggingface.co/settings/tokens\n"
            "2. Run: .venv\\Scripts\\hf.exe auth login\n"
            f"Details: {exc}",
            file=sys.stderr,
        )
        return 2

    username = user_info["name"]
    dataset_repo = f"{username}/{args.dataset_name}"
    space_repo = f"{username}/{args.space_name}"
    print(f"Authenticated as: {username}")
    print(f"Dataset repo:     {dataset_repo}")
    print(f"Space repo:       {space_repo}")

    if not args.skip_assets:
        for local_path, _ in ASSET_FILES:
            if not local_path.is_file():
                print(
                    f"Missing packed asset: {local_path}\n"
                    "Run: .venv\\Scripts\\python.exe src\\pack_deploy_assets.py",
                    file=sys.stderr,
                )
                return 1

        api.create_repo(
            repo_id=dataset_repo,
            repo_type="dataset",
            private=args.private,
            exist_ok=True,
        )
        for local_path, remote_name in ASSET_FILES:
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f"Uploading {remote_name} ({size_mb:.2f} MB) -> {dataset_repo}...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_name,
                repo_id=dataset_repo,
                repo_type="dataset",
                commit_message=f"Upload {remote_name}",
            )

    api.create_repo(
        repo_id=space_repo,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    api.add_space_variable(
        repo_id=space_repo,
        key="MORPHCLIP_ASSETS_REPO",
        value=dataset_repo,
    )

    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        env_vals = dotenv_values(env_path)
        gemini_key = str(env_vals.get("GEMINI_API_KEY") or "").strip()
        if gemini_key:
            api.add_space_secret(
                repo_id=space_repo,
                key="GEMINI_API_KEY",
                value=gemini_key,
            )
            print("Configured GEMINI_API_KEY secret on Space.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        stage_dir = Path(tmp_dir)
        _stage_space_folder(stage_dir)
        print(f"Uploading Space application files -> {space_repo}...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=space_repo,
            repo_type="space",
            commit_message="Deploy MorphCLIP Streamlit app (Docker SDK)",
        )

    runtime = api.get_space_runtime(repo_id=space_repo)
    space_url = f"https://huggingface.co/spaces/{space_repo}"
    app_url = f"https://{username.lower()}-{args.space_name.lower()}.hf.space"
    print("\nDeployment uploaded successfully!")
    print(f"Space page:  {space_url}")
    print(f"Direct URL:  {app_url}")
    print(f"Stage:       {runtime.stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
