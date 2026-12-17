FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000 HF_HOME=/tmp/hf
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
# Run as a non-root user (required by Hugging Face Spaces, good practice everywhere).
RUN useradd -m -u 1000 app
WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch keeps the image small. For a GPU host, use a CUDA base image and drop the index URL.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
COPY --chown=app:app . .
USER app
# Bake the fine-tuned weights into the image so the first request is fast.
RUN python -m coffee_grader.weights
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import os,urllib.request as u;u.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/api/health')"
CMD ["sh", "-c", "python -m web.server --host 0.0.0.0 --port ${PORT} --no-browser"]
