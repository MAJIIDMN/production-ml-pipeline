import pytest

from mlpipe.registry import ModelRegistry, NoProductionModel


@pytest.fixture
def registry(tmp_path):
    for n in (1, 2, 3):
        folder = tmp_path / "credit" / f"v{n}"
        folder.mkdir(parents=True)
        (folder / "model.joblib").touch()
    return ModelRegistry(tmp_path, "credit")


def test_nothing_is_in_production_before_the_first_promotion(registry):
    assert not registry.has_production()
    with pytest.raises(NoProductionModel, match="mlpipe init"):
        registry.production()


def test_rollback_walks_back_through_earlier_production_models(registry):
    registry.promote(1)
    registry.promote(3)
    assert registry.production() == 3
    assert registry.rollback(day=9, reason="bad scores") == 1
    assert ModelRegistry(registry.root, "credit").production() == 1
    assert registry.decisions() == [
        {"day": 9, "event": "rollback", "version": 1, "from": 3, "reason": "bad scores"}
    ]


def test_the_first_model_cannot_be_rolled_back(registry):
    registry.promote(1)
    with pytest.raises(ValueError, match="nothing to roll back to"):
        registry.rollback(day=1, reason="")
    assert registry.production() == 1


def test_an_unknown_version_cannot_be_promoted(registry):
    registry.promote(1)
    with pytest.raises(FileNotFoundError, match="no version 8"):
        registry.promote(8)
    assert registry.production() == 1
