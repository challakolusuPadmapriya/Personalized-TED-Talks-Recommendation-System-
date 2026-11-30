from pathlib import Path
import ast

BASE_DIR = Path(__file__).resolve().parent.parent
DASHBOARD_PATH = BASE_DIR / "dashboard.py"


def test_dashboard_file_exists():
    assert DASHBOARD_PATH.exists()


def test_dashboard_file_not_empty():
    assert DASHBOARD_PATH.stat().st_size > 0


def test_dashboard_python_syntax():
    source = DASHBOARD_PATH.read_text(encoding="utf-8")
    ast.parse(source)


def test_dashboard_uses_streamlit():
    source = DASHBOARD_PATH.read_text(encoding="utf-8")
    assert "streamlit" in source.lower()


def test_dashboard_contains_streamlit_components():
    source = DASHBOARD_PATH.read_text(encoding="utf-8")
    assert "st." in source


def test_recommendation_data_exists():
    metadata = BASE_DIR / "vectorization_output" / "talk_metadata.csv"
    similarity = BASE_DIR / "vectorization_output" / "similarity_matrix.npz"
    assert metadata.exists()
    assert similarity.exists()
