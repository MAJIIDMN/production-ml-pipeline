"""Scores clients with the production model. The daily batch and the API share this path."""

from __future__ import annotations

import uuid

import pandas as pd
from tabkit.versions import Bundle

from mlpipe.feature_store import FeatureStore
from mlpipe.oplog import OpsLog
from mlpipe.registry import ModelRegistry


class Scorer:
    def __init__(self, store: FeatureStore, registry: ModelRegistry, log: OpsLog):
        self.store, self.registry, self.log = store, registry, log
        self._loaded: tuple[int, Bundle] | None = None

    def score(self, client_ids: list[int]) -> pd.DataFrame:
        """Score clients from their latest online features. Unknown clients are left out.

        Every call is logged as a separate request.
        """
        features = self.store.online(client_ids)
        if features.empty:
            return pd.DataFrame(columns=["client_id", "score", "flag", "features_at"])
        return self._predict(features, "api", None, [uuid.uuid4().hex for _ in features.index])

    def score_day(self, day: int, features: pd.DataFrame, event_time: pd.Timestamp) -> pd.DataFrame:
        """Score one day's batch from that day's own features, so a replay cannot see later ones.

        Scoring a day again replaces its predictions.
        """
        keys = [f"batch:{day}:{client}" for client in features["client_id"]]
        return self._predict(features.assign(event_time=event_time), "batch", day, keys)

    def _predict(
        self, features: pd.DataFrame, source: str, day: int | None, request_ids: list[str]
    ) -> pd.DataFrame:
        version, bundle = self._production()
        scored = bundle.score(features)
        self.log.add_predictions(
            [
                {
                    "request_id": key,
                    "source": source,
                    "day": day,
                    "client_id": int(client),
                    "model_version": version,
                    "score": float(score),
                    "flag": bool(flag),
                }
                for key, client, score, flag in zip(
                    request_ids, scored["client_id"], scored["score"], scored["flag"], strict=True
                )
            ]
        )
        return scored.assign(features_at=features["event_time"].to_numpy(), model_version=version)

    def _production(self) -> tuple[int, Bundle]:
        # The pointer is read on every call, so a promotion or rollback needs no restart.
        version = self.registry.production()
        loaded = self._loaded
        if loaded is None or loaded[0] != version:
            loaded = self._loaded = (version, self.registry.load(version))
        return loaded
