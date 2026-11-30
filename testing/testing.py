
import pandas as pd
import pytest
from pathlib import Path

# Find the dataset
PROJECT_FOLDER = Path(__file__).resolve().parent.parent

possible_files = [
    PROJECT_FOLDER / "TED DATASET.csv",
    PROJECT_FOLDER / "data" / "TED DATASET.csv",
    PROJECT_FOLDER / "cleaned_ted_talks.csv",
    PROJECT_FOLDER / "data" / "cleaned_ted_talks.csv"
]

DATASET_PATH = next(
    (file for file in possible_files if file.exists()),
    None
)


@pytest.fixture
def ted_data():
    assert DATASET_PATH is not None, "TED dataset file not found"
    return pd.read_csv(DATASET_PATH)


def test_dataset_exists():
    assert DATASET_PATH is not None


def test_dataset_not_empty(ted_data):
    assert not ted_data.empty


def test_required_columns(ted_data):
    required_columns = ["title", "description", "duration", "url"]
    for column in required_columns:
        assert column in ted_data.columns


def test_no_duplicate_rows(ted_data):
    assert not ted_data.duplicated().any()


def test_title_not_empty(ted_data):
    assert ted_data["title"].notna().all()


def test_duration_is_positive(ted_data):
    assert (ted_data["duration"] > 0).all()


def test_ted_talk_exists(ted_data):
    title_columns = [
        col for col in ["title", "name"]
        if col in ted_data.columns
    ]

    assert title_columns, "No title column found"

    found = ted_data[title_columns].astype(str).apply(
        lambda col: col.str.contains(
            "Do schools kill creativity",
            case=False,
            na=False
        )
    ).any().any()

    assert found, "Ken Robinson TED Talk not found"


def test_urls_are_valid_format(ted_data):
    assert ted_data["url"].notna().all()
    assert ted_data["url"].astype(str).str.startswith(
        "http", na=False
    ).all()


def test_description_not_empty(ted_data):
    assert ted_data["description"].notna().all()
