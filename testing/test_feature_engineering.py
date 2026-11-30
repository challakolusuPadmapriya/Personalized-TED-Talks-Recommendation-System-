from pathlib import Path
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "feature_output" / "ted_features.csv"


@pytest.fixture
def features():
    return pd.read_csv(DATA_PATH)


def test_feature_file_exists():
    assert DATA_PATH.exists()


def test_feature_dataset_not_empty(features):
    assert len(features) > 0


def test_feature_dataset_has_columns(features):
    assert features.shape[1] > 0


def test_feature_dataset_has_expected_rows(features):
    assert len(features) == 2548


def test_feature_values_not_all_missing(features):
    assert features.notna().any().any()


def test_feature_file_not_empty(features):
    assert DATA_PATH.stat().st_size > 0