"""REST micro-service exposing the trained models, with a small web page to try them.

    uvicorn so_tagger.api:app --port 8000      ->  http://localhost:8000/
    SO_TAGGER_MODEL_DIRS=models/franklin_kalfadang_bert uvicorn so_tagger.api:app

Endpoints:
  GET  /          test page: suggested tags per model + the words behind each tag
  GET  /health    liveness, default model, its version and data fingerprint
  GET  /models    loaded models, their version, threshold, test metrics and every known version
  POST /predict   suggested tags for a batch of titles (optional "model" and "version")
  POST /scores    every tag's score for one title, from every loaded model
  POST /predict-file  suggested tags for every title of an uploaded .csv or .txt file
  POST /explain   why a title gets its tags: each word's contribution (TF-IDF model only)
Interactive API documentation at /docs.

Both saved models are loaded when available; one that cannot be loaded (e.g. BERT
without torch, as in the Docker image) is skipped. The first one loaded is the default.
Each model answers with its production version unless a request names another version
whose weights are present; that version is loaded on its first use, then kept in memory.
Every prediction accepts a decision threshold (default: the version's own, tuned on validation)
and a maximum number of tags (default: no cap); they change the suggested tags, never a version
nor its metrics.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, StringConstraints

from so_tagger.config import MODELS_DIR, model_dir_name
from so_tagger.metrics import binarize
from so_tagger.models import TagModel, load_model
from so_tagger.models.base import load_metadata
from so_tagger.registry import available_versions, known_versions, resolve_version_dir

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIRS = [MODELS_DIR / model_dir_name(t) for t in ("tfidf_logreg", "bert")]
INDEX_HTML = Path(__file__).with_name("static") / "index.html"
MAX_FILE_BYTES = 5_000_000
MAX_FILE_TITLES = 5_000

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Threshold = Annotated[float, Field(ge=0, le=1)]
MaxTags = Annotated[int, Field(ge=1)]

THRESHOLD_HELP = "Decision threshold; the version's own, tuned on validation, if omitted"
MAX_TAGS_HELP = "At most this many tags per title, the most likely; no cap if omitted"


class PredictRequest(BaseModel):
    titles: list[Title] = Field(
        min_length=1, max_length=100, examples=[["How to parse JSON in Python?"]]
    )
    model: str | None = Field(default=None, description="Model name; the default model if omitted")
    version: str | None = Field(
        default=None, description="Version id of the model; its production version if omitted"
    )
    threshold: Threshold | None = Field(default=None, description=THRESHOLD_HELP)
    max_tags: MaxTags | None = Field(default=None, description=MAX_TAGS_HELP)


class TagScoreOut(BaseModel):
    tag: str
    score: float


class PredictResponse(BaseModel):
    model: str
    version: str | None  # the version that answered
    predictions: list[list[TagScoreOut]]


class VersionInfo(BaseModel):
    id: str
    production: bool
    has_weights: bool  # selectable; a candidate never promoted has only its metadata here
    trained_at: str | None
    hyperparams: dict[str, Any] | None
    val_metrics: dict[str, float] | None
    test_metrics: dict[str, float] | None
    git_commit: str | None  # commit of the code that trained it
    git_dirty: bool | None  # the code had uncommitted changes
    data_fingerprint: str | None


class ModelInfo(BaseModel):
    name: str
    threshold: float
    test_metrics: dict[str, float] | None
    version: str | None  # version served by default; None for a model not loaded from disk
    versions: list[VersionInfo]  # every known version, the most recent first


class ScoresRequest(BaseModel):
    title: Title = Field(examples=["How to parse JSON in Python?"])
    versions: dict[str, str] = Field(
        default_factory=dict,
        description="Model name -> version id; the others answer with their production version",
        examples=[{}],
    )
    thresholds: dict[str, Threshold] = Field(
        default_factory=dict,
        description="Model name -> decision threshold; the others use their version's own",
        examples=[{}],
    )
    max_tags: MaxTags | None = Field(default=None, description=MAX_TAGS_HELP)


class ModelScores(BaseModel):
    model: str
    version: str | None
    threshold: float  # the threshold applied
    tuned_threshold: float  # the version's own, tuned on validation
    max_tags: int | None  # the cap applied, None: no cap
    predicted: list[TagScoreOut]  # tags kept by the decision rule, most likely first
    scores: list[TagScoreOut]  # every tag of the model, most likely first


class ScoresResponse(BaseModel):
    title: str
    models: list[ModelScores]


class ExplainRequest(BaseModel):
    title: Title = Field(examples=["How to parse JSON in Python?"])
    model: str | None = Field(default=None, description="Model name; the default model if omitted")
    version: str | None = Field(
        default=None, description="Version id of the model; its production version if omitted"
    )
    tags: list[str] | None = Field(
        default=None, max_length=50, description="Tags to explain; the predicted tags if omitted"
    )
    threshold: Threshold | None = Field(
        default=None, description=f"{THRESHOLD_HELP}; only used to predict the tags to explain"
    )
    max_tags: MaxTags | None = Field(
        default=None, description=f"{MAX_TAGS_HELP}; only used to predict the tags to explain"
    )


class TagExplanation(BaseModel):
    tag: str
    score: float
    intercept: float  # log-odds of the tag before any word
    contributions: list[float]  # log-odds each word adds, one per word of the title


class ExplainResponse(BaseModel):
    model: str
    version: str | None
    words: list[str]  # the title split on whitespace
    tags: list[TagExplanation]


class FileRow(BaseModel):
    title: str
    predictions: dict[str, list[TagScoreOut]]  # model name -> suggested tags


class FilePredictResponse(BaseModel):
    filename: str
    models: list[str]
    versions: dict[str, str | None]  # model name -> the version that answered
    thresholds: dict[str, float]  # model name -> the threshold applied
    max_tags: int | None  # the cap applied, None: no cap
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
    version: str | None = None  # None for a model not loaded from disk
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def test_metrics(self) -> dict[str, float] | None:
        return self.metadata.get("test_metrics")

    @property
    def data_fingerprint(self) -> str | None:
        return self.metadata.get("data_fingerprint")


def load_served(version_dir: Path) -> ServedModel:
    model = load_model(version_dir)
    return ServedModel(model, version=version_dir.name, metadata=load_metadata(version_dir))


@dataclass
class ServedType:
    """A model type: the version loaded at startup, and the others loaded on their first use."""

    default: ServedModel  # the production version, unless a version directory was configured
    type_dir: Path | None = None  # None: only the default version can be served
    _loaded: dict[str, ServedModel] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def versions(self) -> list[str]:
        """Selectable versions, the most recent first."""
        if self.type_dir is None:
            return [self.default.version] if self.default.version else []
        return available_versions(self.type_dir)

    def get(self, version: str | None) -> ServedModel:
        """The given version, or the default one; LookupError if its weights are not here."""
        if version is None or version == self.default.version:
            return self.default
        if version not in self.versions():
            raise LookupError(version)
        with self._lock:
            if version not in self._loaded:
                self._loaded[version] = load_served(self.type_dir / version)
            return self._loaded[version]

    def describe(self) -> list[VersionInfo]:
        """Every known version, selectable or not (metadata only), the most recent first."""
        known = self.versions() if self.type_dir is None else known_versions(self.type_dir)
        selectable = set(self.versions())
        infos = []
        for version in known:
            if version == self.default.version:
                metadata = self.default.metadata
            else:
                metadata = load_metadata(self.type_dir / version)
            infos.append(
                VersionInfo(
                    id=version,
                    production=self.type_dir is not None and version == self.default.version,
                    has_weights=version in selectable,
                    trained_at=metadata.get("trained_at"),
                    hyperparams=metadata.get("hyperparams"),
                    val_metrics=metadata.get("val_metrics"),
                    test_metrics=metadata.get("test_metrics"),
                    git_commit=metadata.get("git_commit"),
                    git_dirty=metadata.get("git_dirty"),
                    data_fingerprint=metadata.get("data_fingerprint"),
                )
            )
        return infos


def load_available_models(directories: Sequence[Path]) -> dict[str, ServedType]:
    """Load every model that can be loaded, with its version and test metrics; skip the others.

    A model type directory serves its production version by default, and its other versions
    on request; a version directory serves only itself.
    """
    loaded = {}
    for directory in directories:
        directory = Path(directory)
        try:
            version_dir = resolve_version_dir(directory)
            served = load_served(version_dir)
        except (FileNotFoundError, ImportError) as exc:
            logger.warning("Model in %s not loaded: %s", directory, exc)
            continue
        type_dir = directory if version_dir != directory else None
        loaded[served.model.model_type] = ServedType(served, type_dir=type_dir)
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
            app.state.models = {m.model_type: ServedType(ServedModel(m)) for m in injected}
        yield

    app = FastAPI(title="StackOverflow Tag Predictor", version="0.2.0", lifespan=lifespan)

    def get_type(name: str | None) -> ServedType:
        types = app.state.models
        if name is None:
            return next(iter(types.values()))
        if name not in types:
            raise HTTPException(404, f"Unknown model {name!r}; available: {list(types)}")
        return types[name]

    def per_model(items: list[str] | None, what: str) -> dict[str, str]:
        """'<model>:<value>' query items -> {model: value}; 404 for an unknown model."""
        chosen = {}
        for item in items or []:
            name, sep, value = item.partition(":")
            if not sep or not value:
                raise HTTPException(422, f"{item!r} is not '<model>:<{what}>'")
            get_type(name)  # 404 for an unknown model
            chosen[name] = value
        return chosen

    def get_served(name: str | None, version: str | None = None) -> ServedModel:
        served_type = get_type(name)
        try:
            return served_type.get(version)
        except LookupError:
            raise HTTPException(
                404,
                f"Version {version!r} of {served_type.default.model.model_type!r} is not "
                f"available here; available: {served_type.versions()}",
            ) from None

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> str:
        return INDEX_HTML.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, str | None]:
        default = get_served(None)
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
                threshold=served_type.default.model.threshold,
                test_metrics=served_type.default.test_metrics,
                version=served_type.default.version,
                versions=served_type.describe(),
            )
            for name, served_type in app.state.models.items()
        ]

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        served = get_served(request.model, request.version)
        predictions = [
            [TagScoreOut(tag=t.tag, score=t.score) for t in tags]
            for tags in served.model.predict(request.titles, request.threshold, request.max_tags)
        ]
        return PredictResponse(
            model=served.model.model_type, version=served.version, predictions=predictions
        )

    @app.post("/scores", response_model=ScoresResponse)
    def scores(request: ScoresRequest) -> ScoresResponse:
        for name in [*request.versions, *request.thresholds]:
            get_type(name)  # 404 for an unknown model
        results = []
        for name in app.state.models:
            served = get_served(name, request.versions.get(name))
            model = served.model
            threshold = request.thresholds.get(name, model.threshold)
            proba = model.predict_proba([request.title])
            selected = binarize(proba, threshold, request.max_tags)[0]  # same rule as /predict
            classes = model.label_space.classes
            ranked = [
                (TagScoreOut(tag=classes[i], score=round(float(proba[0, i]), 4)), selected[i])
                for i in proba[0].argsort()[::-1]
            ]
            results.append(
                ModelScores(
                    model=name,
                    version=served.version,
                    threshold=threshold,
                    tuned_threshold=model.threshold,
                    max_tags=request.max_tags,
                    predicted=[score for score, kept in ranked if kept],
                    scores=[score for score, _ in ranked],
                )
            )
        return ScoresResponse(title=request.title, models=results)

    @app.post("/explain", response_model=ExplainResponse)
    def explain(request: ExplainRequest) -> ExplainResponse:
        served = get_served(request.model, request.version)
        model = served.model
        tags = request.tags
        if tags is None:
            predicted = model.predict([request.title], request.threshold, request.max_tags)
            tags = [t.tag for t in predicted[0]]
        unknown = [tag for tag in tags if tag not in model.label_space.classes]
        if unknown:
            raise HTTPException(404, f"Unknown tags {unknown} for {model.model_type!r}")
        try:
            explanation = model.explain(request.title, tags)
        except NotImplementedError as exc:
            raise HTTPException(422, str(exc)) from exc
        proba = model.predict_proba([request.title])[0]
        return ExplainResponse(
            model=model.model_type,
            version=served.version,
            words=explanation.words,
            tags=[
                TagExplanation(
                    tag=tag,
                    score=round(float(proba[model.label_space.classes.index(tag)]), 4),
                    intercept=round(float(explanation.intercepts[i]), 4),
                    contributions=[round(float(c), 4) for c in explanation.contributions[i]],
                )
                for i, tag in enumerate(tags)
            ],
        )

    @app.post("/predict-file", response_model=FilePredictResponse)
    def predict_file(
        file: Annotated[UploadFile, File(description=".csv (column 'title') or .txt")],
        model: Annotated[str | None, Query(description="One model; all if omitted")] = None,
        version: Annotated[
            list[str] | None,
            Query(
                description="'<model>:<version id>', repeatable; "
                "the models not named answer with their production version"
            ),
        ] = None,
        threshold: Annotated[
            list[str] | None,
            Query(
                description="'<model>:<decision threshold>', repeatable; "
                "the models not named use their version's own, tuned on validation"
            ),
        ] = None,
        max_tags: Annotated[int | None, Query(ge=1, description=MAX_TAGS_HELP)] = None,
    ) -> FilePredictResponse:
        chosen = per_model(version, "version id")
        thresholds = {}
        for name, value in per_model(threshold, "threshold").items():
            try:
                thresholds[name] = float(value)
            except ValueError:
                thresholds[name] = float("nan")
            if not 0 <= thresholds[name] <= 1:  # NaN included
                raise HTTPException(422, f"threshold {value!r} of {name!r} is not in [0, 1]")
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

        if model is not None:
            get_type(model)  # 404 for an unknown model
        names = list(app.state.models) if model is None else [model]
        served = {name: get_served(name, chosen.get(name)) for name in names}
        predictions = {
            name: served[name].model.predict(titles, thresholds.get(name), max_tags)
            for name in names
        }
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
            versions={name: served[name].version for name in names},
            thresholds={name: thresholds.get(name, served[name].model.threshold) for name in names},
            max_tags=max_tags,
            n_titles=len(titles),
            n_duplicates=len(all_titles) - len(titles),
            rows=rows,
        )

    return app


app = create_app()
