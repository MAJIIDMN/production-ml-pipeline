"""Online scoring: POST /predict reads the feature store and the production model."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mlpipe.config import Settings
from mlpipe.feature_store import FeatureStore
from mlpipe.oplog import OpsLog
from mlpipe.registry import ModelRegistry, NoProductionModel
from mlpipe.scoring import Scorer

# SQLite integers are 64-bit; a larger id would fail inside the query.
MAX_ID = 2**63 - 1


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_id: int = Field(gt=0, le=MAX_ID)


class Prediction(BaseModel):
    client_id: int
    default_probability: float
    flagged: bool
    model_version: int
    features_at: datetime


def create_app(settings: Settings) -> FastAPI:
    root = settings.runs_dir
    registry = ModelRegistry(root / "models", settings.name)
    scorer = Scorer(FeatureStore(root / "store"), registry, OpsLog(root / "ops.db"))
    app = FastAPI(title="Credit default scoring", version="1")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": settings.name, "version": _production(registry)}

    @app.post("/predict")
    def predict(request: PredictRequest) -> Prediction:
        _production(registry)
        scored = scorer.score([request.client_id])
        if scored.empty:
            raise HTTPException(404, f"no features for client {request.client_id}")
        row = scored.iloc[0]
        return Prediction(
            client_id=row["client_id"],
            default_probability=row["score"],
            flagged=row["flag"],
            model_version=row["model_version"],
            features_at=row["features_at"],
        )

    return app


def _production(registry: ModelRegistry) -> int:
    try:
        return registry.production()
    except NoProductionModel as e:
        raise HTTPException(503, str(e)) from e
