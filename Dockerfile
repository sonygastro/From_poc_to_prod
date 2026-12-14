# Micro-service image serving the TF-IDF model (light: no torch): its production version by
# default, and any other version whose weights are in the build context on request.
# Build:  docker build -t so-tagger .
# Run:    docker run -p 8000:8000 so-tagger   ->  http://localhost:8000/
#         listens on $PORT when the hosting platform sets it, 8000 otherwise.

# Every version with its weights reaches the image: from a git checkout (CI, Render), the former
# production versions (ADR-0001). The build fails if the pointer names a version without weights.
FROM python:3.12-slim AS model-versions
COPY models/franklin_kalfadang_tfidf_logreg /out
RUN version="$(tr -d '[:space:]' < /out/PRODUCTION)" \
 && test -n "$version" && test -f "/out/$version/metadata.json" \
 && test -n "$(find "/out/$version" -type f ! -name metadata.json)"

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

COPY --from=model-versions /out ./models/franklin_kalfadang_tfidf_logreg
ENV SO_TAGGER_MODEL_DIR=/app/models/franklin_kalfadang_tfidf_logreg

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'))"
CMD ["sh", "-c", "exec uvicorn so_tagger.api:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
