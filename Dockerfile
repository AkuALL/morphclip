FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HUB_DISABLE_XET=1 \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

COPY --chown=user:user requirements-space.txt .
RUN pip install --no-cache-dir -r requirements-space.txt

# Pre-cache OpenCLIP ViT-B-32 weights in the image for fast Space startup
RUN python -c "import open_clip; open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')"

COPY --chown=user:user app.py .
COPY --chown=user:user .streamlit/ .streamlit/
COPY --chown=user:user src/ src/
COPY --chown=user:user artifacts/cirr_50k_index.csv artifacts/
COPY --chown=user:user artifacts/gallery_index.csv artifacts/
COPY --chown=user:user artifacts/caption_cache_cirr.json artifacts/
COPY --chown=user:user artifacts/caption_cache_fashion.json artifacts/

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
