# Micro-service image serving the production version of the TF-IDF model (light: no torch).
# Build:  docker build -t so-tagger .
# Run:    docker run -p 8000:8000 so-tagger   ->  http://localhost:8000/
#         listens on $PORT when the hosting platform sets it, 8000 otherwise.

# The production version is read from the pointer, so CI and the host build the same image
# without any build argument; only that version reaches the final image.
FROM python:3.12-slim AS production-model
COPY models/franklin_kalfadang_tfidf_logreg /models/tfidf_logreg
RUN version="$(tr -d '[:space:]' < /models/tfidf_logreg/PRODUCTION)" \
 && test -n "$version" && test -d "/models/tfidf_logreg/$version" \
 && mkdir -p /out \
 && cp /models/tfidf_logreg/PRODUCTION /out/ \
 && cp -r "/models/tfidf_logreg/$version" /out/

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

COPY --from=production-model /out ./models/franklin_kalfadang_tfidf_logreg
ENV SO_TAGGER_MODEL_DIR=/app/models/franklin_kalfadang_tfidf_logreg

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'))"
CMD ["sh", "-c", "exec uvicorn so_tagger.api:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
