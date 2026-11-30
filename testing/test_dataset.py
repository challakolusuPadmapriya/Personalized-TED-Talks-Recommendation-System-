from pathlib import Path
import pandas as pd
import pytest

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset locations
DATASET_PATHS = [
    BASE_DIR / "vectorization_output" / "talk_metadata.csv",
    BASE_DIR / "feature_output" / "ted_features.csv"
]

# Find available dataset
DATASET = next(
    (path for path in DATASET_PATHS if path.exists()),
    None
)


@pytest.fixture
def dataset():
    assert DATASET is not None, "Dataset file not found"

    df = pd.read_csv(DATASET)

    return df


def test_dataset_exists():
    assert DATASET is not None
    assert DATASET.exists()


def test_dataset_not_empty(dataset):
    assert len(dataset) > 0


def test_required_columns(dataset):

    required_columns = [
        "title",
        "description",
        "duration",
        "main_speaker",
        "tags",
        "url"
    ]

    for column in required_columns:
        assert column in dataset.columns, f"Missing column: {column}"


def test_no_duplicate_titles(dataset):
    assert dataset["title"].duplicated().sum() == 0


def test_no_missing_titles(dataset):
    assert dataset["title"].notna().all()


def test_dataset_shape(dataset):
    assert dataset.shape[0] > 0
    assert dataset.shape[1] > 0


def test_dataset_file_format():
    assert DATASET.suffix == ".csv"