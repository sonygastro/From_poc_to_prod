"""REST micro-service exposing a trained model.

    uvicorn so_tagger.api:app --port 8000
    SO_TAGGER_MODEL_DIR=models/franklin_kalfadang_bert uvicorn so_tagger.api:app

Endpoints: GET /health, POST /predict  — interactive docs at /docs.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints

from so_tagger.config import MODELS_DIR, model_dir_name
from so_tagger.models import TagModel, load_model

DEFAULT_MODEL_DIR = MODELS_DIR / model_dir_name("tfidf_logreg")

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class PredictRequest(BaseModel):
    titles: list[Title] = Field(
        min_length=1, max_length=100, examples=[["How to parse JSON in Python?"]]
    )


class TagScoreOut(BaseModel):
    tag: str
    score: float


class PredictResponse(BaseModel):
    model: str
    predictions: list[list[TagScoreOut]]


def create_app(model: TagModel | None = None) -> FastAPI:
    """Build the app; the model is injected in tests, otherwise loaded from disk at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model or load_model(
            Path(os.environ.get("SO_TAGGER_MODEL_DIR", DEFAULT_MODEL_DIR))
        )
        yield

    app = FastAPI(title="StackOverflow Tag Predictor", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": app.state.model.model_type}

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        loaded: TagModel = app.state.model
        predictions = [
            [TagScoreOut(tag=t.tag, score=t.score) for t in tags]
            for tags in loaded.predict(request.titles)
        ]
        return PredictResponse(model=loaded.model_type, predictions=predictions)

    return app


app = create_app()
