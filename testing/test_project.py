from pathlib import Path
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "vectorization_output" / "talk_metadata.csv"


@pytest.fixture
def dataset():
    return pd.read_csv(DATA_PATH)


def test_dataset_exists():
    assert DATA_PATH.exists()


def test_dataset_not_empty(dataset):
    assert len(dataset) > 0


def test_required_columns(dataset):
    required = [
        "title",
        "description",
        "duration",
        "main_speaker",
        "tags",
        "url"
    ]

    for column in required:
        assert column in dataset.columns


def test_missing_titles(dataset):
    assert dataset["title"].notna().all()


def test_duplicate_records(dataset):
    assert dataset["title"].duplicated().sum() == 0


def test_required_features(dataset):
    assert "title" in dataset.columns
    assert "tags" in dataset.columns
    assert "description" in dataset.columns