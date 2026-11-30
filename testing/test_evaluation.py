from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

EVAL_DIR = BASE_DIR / "module5_evaluation" / "evaluation_output"


def test_evaluation_folder_exists():
    assert EVAL_DIR.exists()


def test_detailed_evaluation_exists():
    path = EVAL_DIR / "detailed_evaluation.csv"
    assert path.exists()


def test_model_comparison_exists():
    path = EVAL_DIR / "model_comparison.csv"
    assert path.exists()


def test_evaluation_report_exists():
    path = EVAL_DIR / "evaluation_report.txt"
    assert path.exists()


def test_evaluation_metrics_are_valid():
    path = EVAL_DIR / "detailed_evaluation.csv"
    df = pd.read_csv(path)

    assert not df.empty
    assert df.notna().any().any()


def test_evaluation_values_are_finite():
    path = EVAL_DIR / "detailed_evaluation.csv"
    df = pd.read_csv(path)

    numeric = df.select_dtypes(include=[np.number])

    assert len(numeric.columns) > 0
    assert np.isfinite(numeric.to_numpy()).all()