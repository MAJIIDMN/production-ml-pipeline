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

    def score(self, client_ids: list[int], day: int | None = None) -> pd.DataFrame:
        """Score known clients from their latest online features and log every prediction.

        With `day` this is that day's batch, and scoring it again replaces it. Without `day` each
        call is a separate online request.
        """
        version, bundle = self._production()
        features = self.store.online(client_ids)
        if features.empty:
            return pd.DataFrame(columns=["client_id", "score", "flag", "features_at"])
        scored = bundle.score(features)
        source = "api" if day is None else "batch"
        self.log.add_predictions(
            [
                {
                    "request_id": uuid.uuid4().hex if day is None else f"batch:{day}:{client}",
                    "source": source,
                    "day": day,
                    "client_id": int(client),
                    "model_version": version,
                    "score": float(score),
                    "flag": bool(flag),
                }
                for client, score, flag in scored[["client_id", "score", "flag"]].itertuples(
                    index=False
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
