"""Automated reference & edited caption generator powered by Gemini API with disk caching."""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_SYSTEM_PROMPT_TEMPLATE = """You are a concise visual caption editor for a Composed Image Retrieval system (CLIP-based).
Given a reference image and a requested modification, produce TWO short, concrete, CLIP-friendly English descriptions:
1. "reference_caption": A factual 1-sentence description of what is currently visible in the reference image (main object(s), count, colors, pose/action, and setting/background).
2. "edited_caption": A factual 1-sentence description of the TARGET image after applying the requested modification while preserving all unmodified visual traits from the reference image.

Rules:
- Be concrete and visual (avoid meta phrases like "the image should show", "change it to", "instead of", or "make it").
- Keep each caption under 28 words so it fits cleanly inside CLIP's 77-token window.
- Handle negations explicitly by describing what IS present in the target scene rather than repeating negated words.
- Domain context: {domain_hint}

Respond strictly as a JSON object with keys "reference_caption" and "edited_caption"."""


def _domain_hint(domain: str) -> str:
    if domain == "fashion":
        return "E-commerce clothing item (focus on garment type, color, pattern/print, sleeve length, collar, fit)."
    if domain == "general":
        return "General photograph or product photo (focus on main object or garment, count, colors, pattern/print, pose/action, and setting)."
    return "Real-world photograph (focus on main objects, animal/person/item counts, colors, actions, and background scene)."


def _image_hash(image: Image.Image) -> str:
    """Stable short hash for an image to key the local caption cache."""
    thumb = image.convert("RGB").resize((128, 128))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def _make_cache_key(image_key: str, modification_text: str, domain: str, model: str) -> str:
    raw = f"{model}|{domain}|{image_key}|{modification_text.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class GeminiCaptionEditor:
    """Generates (reference_caption, edited_caption) pairs via Gemini API with JSON disk cache."""

    def __init__(
        self,
        cache_path: Path | None = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.cache_path = cache_path or (ARTIFACTS_DIR / "caption_cache.json")
        self._cache: dict[str, dict[str, str]] = {}
        self._client = None
        self._load_cache()

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def _load_cache(self) -> None:
        if self.cache_path.is_file():
            try:
                with self.cache_path.open("r", encoding="utf-8") as f:
                    self._cache = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._cache = {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_suffix(".tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(self._cache, f, indent=2, ensure_ascii=False)
            tmp_path.replace(self.cache_path)
        except OSError:
            # Read-only or ephemeral container filesystems keep cache in memory for the session
            pass

    def _get_client(self):
        if self._client is None:
            if not self.has_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your_key> to .env "
                    "or set it as an environment variable."
                )
            from google import genai  # local import so offline cache reads don't require client init

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(
        self,
        image: Image.Image,
        modification_text: str,
        domain: str = "real_life",
        image_id: str | None = None,
        max_retries: int = 4,
    ) -> dict[str, str]:
        """Return {'reference_caption': ..., 'edited_caption': ..., 'source': 'cache'|'gemini'|'fallback'}."""
        img_key = image_id if image_id else _image_hash(image)
        cache_key = _make_cache_key(img_key, modification_text, domain, self.model_name)

        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return {
                "reference_caption": cached["reference_caption"],
                "edited_caption": cached["edited_caption"],
                "source": "cache",
            }

        client = self._get_client()
        from google.genai import types

        # Resize large images to <=512px max side to keep API latency & token cost tiny
        rgb_img = image.convert("RGB")
        rgb_img.thumbnail((512, 512))

        prompt = (
            f"{_SYSTEM_PROMPT_TEMPLATE.format(domain_hint=_domain_hint(domain))}\n\n"
            f"Requested modification: \"{modification_text.strip()}\""
        )

        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[rgb_img, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                raw_text = (response.text or "").strip()
                parsed = json.loads(raw_text)
                ref_cap = str(parsed.get("reference_caption", "")).strip()
                edit_cap = str(parsed.get("edited_caption", "")).strip()
                if not ref_cap or not edit_cap:
                    raise ValueError(f"Incomplete JSON response from Gemini: {raw_text}")

                self._cache[cache_key] = {
                    "reference_caption": ref_cap,
                    "edited_caption": edit_cap,
                    "image_key": img_key,
                    "modification_text": modification_text.strip(),
                }
                self._save_cache()
                return {
                    "reference_caption": ref_cap,
                    "edited_caption": edit_cap,
                    "source": "gemini",
                }
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait_s = min(30.0, 2.0 ** (attempt + 1))
                # Handle 429 rate-limit slightly more generously
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    wait_s = min(60.0, 6.0 * (attempt + 1))
                time.sleep(wait_s)

        raise RuntimeError(f"Gemini caption generation failed after {max_retries} retries: {last_err}")

    def generate_or_fallback(
        self,
        image: Image.Image,
        modification_text: str,
        domain: str = "real_life",
        image_id: str | None = None,
    ) -> dict[str, str]:
        """Use Gemini if key is configured; otherwise gracefully fall back for offline UI testing."""
        if not self.has_api_key:
            img_key = image_id if image_id else _image_hash(image)
            cache_key = _make_cache_key(img_key, modification_text, domain, self.model_name)
            if cache_key in self._cache:
                cached = self._cache[cache_key]
                return {
                    "reference_caption": cached["reference_caption"],
                    "edited_caption": cached["edited_caption"],
                    "source": "cache",
                }
            prefix = "a photo of a shirt" if domain == "fashion" else "a photo"
            return {
                "reference_caption": prefix,
                "edited_caption": f"{prefix}, {modification_text.strip()}",
                "source": "fallback",
            }
        return self.generate(image, modification_text, domain=domain, image_id=image_id)
