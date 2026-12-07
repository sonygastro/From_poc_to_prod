# Micro-service image serving the TF-IDF model (light: no torch).
# Build:  docker build -t so-tagger .
# Run:    docker run -p 8000:8000 so-tagger   ->  http://localhost:8000/docs
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /bin/uv

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1

# Exact versions from uv.lock: a pickled scikit-learn model must be loaded with
# the scikit-learn version that produced it.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH"

COPY models/franklin_kalfadang_tfidf_logreg ./models/franklin_kalfadang_tfidf_logreg
ENV SO_TAGGER_MODEL_DIR=/app/models/franklin_kalfadang_tfidf_logreg

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "so_tagger.api:app", "--host", "0.0.0.0", "--port", "8000"]
