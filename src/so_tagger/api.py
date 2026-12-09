"""REST micro-service exposing the trained models, with a small web page to try them.

    uvicorn so_tagger.api:app --port 8000      ->  http://localhost:8000/
    SO_TAGGER_MODEL_DIRS=models/franklin_kalfadang_bert uvicorn so_tagger.api:app

Endpoints:
  GET  /          test page: suggested tags per model + parity plot of the two models
  GET  /health    liveness, default model, its version and data fingerprint
  GET  /models    loaded models, their version, threshold and test metrics
  POST /predict   suggested tags for a batch of titles (optional "model")
  POST /scores    every tag's score for one title, from every loaded model
  POST /predict-file  suggested tags for every title of an uploaded .csv or .txt file
Interactive API documentation at /docs.

Both saved models are loaded when available; one that cannot be loaded (e.g. BERT
without torch, as in the Docker image) is skipped. The first one loaded is the default.
"""

from __future__ import annotations

import io
import logging
import os
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, StringConstraints

from so_tagger.config import MODELS_DIR, model_dir_name
from so_tagger.metrics import binarize
from so_tagger.models import TagModel, load_model
from so_tagger.models.base import load_metadata
from so_tagger.registry import resolve_version_dir

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIRS = [MODELS_DIR / model_dir_name(t) for t in ("tfidf_logreg", "bert")]
INDEX_HTML = Path(__file__).with_name("static") / "index.html"
MAX_FILE_BYTES = 5_000_000
MAX_FILE_TITLES = 5_000

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class PredictRequest(BaseModel):
    titles: list[Title] = Field(
        min_length=1, max_length=100, examples=[["How to parse JSON in Python?"]]
    )
    model: str | None = Field(default=None, description="Model name; the default model if omitted")


class TagScoreOut(BaseModel):
    tag: str
    score: float


class PredictResponse(BaseModel):
    model: str
    predictions: list[list[TagScoreOut]]


class ModelInfo(BaseModel):
    name: str
    threshold: float
    test_metrics: dict[str, float] | None
    version: str | None  # model version id; None for a model not loaded from disk


class ScoresRequest(BaseModel):
    title: Title = Field(examples=["How to parse JSON in Python?"])


class ModelScores(BaseModel):
    model: str
    threshold: float
    predicted: list[TagScoreOut]  # tags kept by the decision rule, most likely first
    scores: list[TagScoreOut]  # every tag of the model, most likely first


class ScoresResponse(BaseModel):
    title: str
    models: list[ModelScores]


class FileRow(BaseModel):
    title: str
    predictions: dict[str, list[TagScoreOut]]  # model name -> suggested tags


class FilePredictResponse(BaseModel):
    filename: str
    models: list[str]
    n_titles: int
    n_duplicates: int  # repeated titles, predicted once
    rows: list[FileRow]


def read_titles(filename: str, content: bytes) -> list[str]:
    """Titles of an uploaded file, in order, blanks removed.

    .csv: the "title" column if there is one (case ignored), else the first column.
    Anything else: plain text, one title per line.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    if filename.lower().endswith(".csv"):
        try:
            frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise HTTPException(422, f"Unreadable CSV file: {exc}") from exc
        columns = {str(c).strip().lower(): c for c in frame.columns}
        if not columns:
            raise HTTPException(422, "The CSV file has no column")
        values = frame[columns.get("title", frame.columns[0])].tolist()
    else:
        values = text.splitlines()
    return [v.strip() for v in values if v.strip()]


def model_dirs_from_env() -> list[Path]:
    """SO_TAGGER_MODEL_DIRS (comma-separated) or SO_TAGGER_MODEL_DIR, else both saved models."""
    value = os.environ.get("SO_TAGGER_MODEL_DIRS") or os.environ.get("SO_TAGGER_MODEL_DIR")
    if not value:
        return DEFAULT_MODEL_DIRS
    return [Path(part.strip()) for part in value.split(",") if part.strip()]


@dataclass(frozen=True)
class ServedModel:
    model: TagModel
    test_metrics: dict[str, float] | None = None
    version: str | None = None
    data_fingerprint: str | None = None


def load_available_models(directories: Sequence[Path]) -> dict[str, ServedModel]:
    """Load every model that can be loaded, with its version and test metrics; skip the others.

    A model type directory serves its production version; a version directory serves itself.
    """
    loaded = {}
    for directory in directories:
        try:
            version_dir = resolve_version_dir(directory)
            model = load_model(version_dir)
        except (FileNotFoundError, ImportError) as exc:
            logger.warning("Model in %s not loaded: %s", directory, exc)
            continue
        metadata = load_metadata(version_dir)
        loaded[model.model_type] = ServedModel(
            model,
            test_metrics=metadata.get("test_metrics"),
            version=version_dir.name,
            data_fingerprint=metadata.get("data_fingerprint"),
        )
    if not loaded:
        raise RuntimeError(f"No model could be loaded from {[str(d) for d in directories]}")
    return loaded


def create_app(models: TagModel | Sequence[TagModel] | None = None) -> FastAPI:
    """Build the app; models are injected in tests, otherwise loaded from disk at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if models is None:
            app.state.models = load_available_models(model_dirs_from_env())
        else:
            injected = [models] if isinstance(models, TagModel) else list(models)
            app.state.models = {m.model_type: ServedModel(m) for m in injected}
        yield

    app = FastAPI(title="StackOverflow Tag Predictor", version="0.2.0", lifespan=lifespan)

    def get_model(name: str | None) -> TagModel:
        served = app.state.models
        if name is None:
            return next(iter(served.values())).model
        if name not in served:
            raise HTTPException(404, f"Unknown model {name!r}; available: {list(served)}")
        return served[name].model

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> str:
        return INDEX_HTML.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, str | None]:
        default = next(iter(app.state.models.values()))
        return {
            "status": "ok",
            "model": default.model.model_type,
            "version": default.version,
            "data_fingerprint": default.data_fingerprint,
        }

    @app.get("/models", response_model=list[ModelInfo])
    def list_models() -> list[ModelInfo]:
        return [
            ModelInfo(
                name=name,
                threshold=served.model.threshold,
                test_metrics=served.test_metrics,
                version=served.version,
            )
            for name, served in app.state.models.items()
        ]

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model = get_model(request.model)
        predictions = [
            [TagScoreOut(tag=t.tag, score=t.score) for t in tags]
            for tags in model.predict(request.titles)
        ]
        return PredictResponse(model=model.model_type, predictions=predictions)

    @app.post("/scores", response_model=ScoresResponse)
    def scores(request: ScoresRequest) -> ScoresResponse:
        results = []
        for name, served in app.state.models.items():
            model = served.model
            proba = model.predict_proba([request.title])
            selected = binarize(proba, model.threshold)[0]  # same rule as /predict
            classes = model.label_space.classes
            ranked = [
                (TagScoreOut(tag=classes[i], score=round(float(proba[0, i]), 4)), selected[i])
                for i in proba[0].argsort()[::-1]
            ]
            results.append(
                ModelScores(
                    model=name,
                    threshold=model.threshold,
                    predicted=[score for score, kept in ranked if kept],
                    scores=[score for score, _ in ranked],
                )
            )
        return ScoresResponse(title=request.title, models=results)

    @app.post("/predict-file", response_model=FilePredictResponse)
    def predict_file(
        file: Annotated[UploadFile, File(description=".csv (column 'title') or .txt")],
        model: Annotated[str | None, Query(description="One model; all if omitted")] = None,
    ) -> FilePredictResponse:
        content = file.file.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(413, f"File larger than {MAX_FILE_BYTES // 1_000_000} MB")
        all_titles = read_titles(file.filename or "", content)
        titles = list(dict.fromkeys(all_titles))  # unique, in order of appearance
        if not titles:
            raise HTTPException(422, "No title found in the file")
        if len(titles) > MAX_FILE_TITLES:
            raise HTTPException(
                422, f"{len(titles)} titles in the file, at most {MAX_FILE_TITLES} accepted"
            )

        names = list(app.state.models) if model is None else [get_model(model).model_type]
        predictions = {name: get_model(name).predict(titles) for name in names}
        rows = [
            FileRow(
                title=title,
                predictions={
                    name: [TagScoreOut(tag=t.tag, score=t.score) for t in predictions[name][i]]
                    for name in names
                },
            )
            for i, title in enumerate(titles)
        ]
        return FilePredictResponse(
            filename=file.filename or "",
            models=names,
            n_titles=len(titles),
            n_duplicates=len(all_titles) - len(titles),
            rows=rows,
        )

    return app


app = create_app()
