
from pathlib import Path
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "vectorization_output" / "talk_metadata.csv"


@pytest.fixture
def dataset():
    return pd.read_csv(DATA_PATH)


def test_preprocessed_dataset_exists():
    assert DATA_PATH.exists()


def test_text_columns_available(dataset):
    columns = ["title", "description", "tags", "transcript"]

    for column in columns:
        assert column in dataset.columns


def test_titles_not_missing(dataset):
    assert dataset["title"].notna().all()


def test_text_columns_are_strings(dataset):
    for column in ["title", "description", "tags"]:
        assert dataset[column].dropna().map(
            lambda x: isinstance(x, str)
        ).all()


def test_no_empty_titles(dataset):
    assert (dataset["title"].astype(str).str.strip() != "").all()


def test_dataset_has_records(dataset):
    assert len(dataset) > 0
