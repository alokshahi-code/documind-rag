# One container runs both services:
#   - FastAPI on 127.0.0.1:8000 (internal only)
#   - Streamlit on 0.0.0.0:7860 (public)
# The UI talks to the API over localhost inside the container, so one URL
# serves the whole app. Works on Hugging Face Spaces (Docker), Railway, Fly.io,
# or any host that runs a Dockerfile.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    BACKEND_URL=http://127.0.0.1:8000 \
    API_PORT=8000 \
    PORT=7860 \
    ANONYMIZED_TELEMETRY=False

# libgomp1 is used by some ChromaDB / onnxruntime builds.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Hugging Face Spaces runs containers as UID 1000, so use a matching user.
RUN useradd -m -u 1000 user
COPY --chown=user:user . .
RUN chmod +x start.sh \
    && mkdir -p storage \
    && chown -R user:user /app

USER user

EXPOSE 7860

CMD ["./start.sh"]
