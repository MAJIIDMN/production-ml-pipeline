import pandas as pd
import pytest
from conftest import SAMPLE

from mlpipe import features, source


@pytest.fixture
def client():
    record = {name: 0 for name in source.COLUMNS.values()}
    record |= {"client_id": 1, "credit_limit": 1000, "education": 2, "bill_1": 800, "bill_6": 300}
    record |= {"bill_2": 400, "paid_1": 100, "delay_1": 2, "delay_3": 1, "delay_4": -1}
    return pd.DataFrame([record])


def test_features_of_a_hand_checked_client(client):
    row = features.build(client).iloc[0]
    assert row["utilisation"] == 0.8
    assert row["utilisation_mean"] == 0.25
    assert row["balance_trend"] == 0.5
    assert row["pay_ratio"] == pytest.approx(100 / 700)
    assert row["last_payment_share"] == 0.1
    assert (row["delay_last"], row["delay_max"], row["months_late"]) == (2, 2, 2)


def test_pay_ratio_is_missing_when_nothing_was_billed(client):
    client[["bill_2", "bill_6"]] = 0
    assert features.build(client)["pay_ratio"].isna().all()


def test_a_client_gets_the_same_features_alone_and_in_a_batch():
    records = source.read(SAMPLE).head(50)
    batch = features.build(records)
    alone = features.build(records.iloc[[7]])
    assert alone.iloc[0].equals(batch.iloc[7])


def test_protected_attributes_are_not_features():
    built = features.build(source.read(SAMPLE).head(5))
    assert not {"sex", "marriage", "age"} & set(built.columns)
    assert set(built.columns) == {"client_id", *features.FEATURES}
