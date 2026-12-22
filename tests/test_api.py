"""The API and the daily batch must agree, and the API must follow promotions and rollbacks."""

import pytest
from fastapi.testclient import TestClient

from mlpipe.api import create_app
from mlpipe.daily import Pipeline


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    from conftest import ROOT, SAMPLE

    from mlpipe.config import load_settings

    settings = load_settings(
        ROOT / "configs/sample.yaml",
        {"runs_dir": str(tmp_path_factory.mktemp("api")), "feed": {"path": str(SAMPLE)}},
    )
    pipeline = Pipeline(settings)
    pipeline.init()
    pipeline.run_day(1)
    return pipeline


@pytest.fixture(scope="module")
def client(pipeline):
    return TestClient(create_app(pipeline.settings))


def test_online_and_batch_scores_are_identical(client, pipeline):
    batch = pipeline.log.predictions(1)
    for row in batch.head(20).itertuples():
        body = client.post("/predict", json={"client_id": row.client_id}).json()
        assert body["default_probability"] == row.score
        assert body["flagged"] == bool(row.flag)
        assert body["model_version"] == 1
        assert body["features_at"] == "2025-01-01T00:00:00"


def test_online_requests_leave_the_batch_record_alone(client, pipeline):
    before = pipeline.log.predictions(1)
    client.post("/predict", json={"client_id": int(before["client_id"][0])})
    assert pipeline.log.predictions(1).equals(before)


def test_unknown_client_is_a_404(client):
    response = client.post("/predict", json={"client_id": 999_999_999})
    assert response.status_code == 404
    assert "999999999" in response.json()["detail"]


@pytest.mark.parametrize(
    "body", [{}, {"client_id": "x"}, {"client_id": -1}, {"client_id": 2**63}, {"id": 1}]
)
def test_malformed_requests_are_a_422(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_a_running_api_follows_promotion_and_rollback(client, pipeline):
    known = int(pipeline.log.predictions(1)["client_id"][0])
    challenger = pipeline.retrain(day=1, last_labelled=-2, trigger="test")["version"]
    pipeline.registry.promote(challenger)
    assert client.get("/health").json()["version"] == challenger
    assert client.post("/predict", json={"client_id": known}).json()["model_version"] == challenger
    pipeline.registry.rollback(day=1, reason="test")
    assert client.post("/predict", json={"client_id": known}).json()["model_version"] == 1


def test_without_a_model_the_api_is_unavailable(settings):
    empty = TestClient(create_app(settings))
    assert empty.get("/health").status_code == 503
    assert empty.post("/predict", json={"client_id": 1}).status_code == 503
