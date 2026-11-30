from pathlib import Path
import joblib
import scipy.sparse as sp

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "vectorization_output"

VECTORIZER_PATH = OUTPUT_DIR / "tfidf_vectorizer.joblib"
MATRIX_PATH = OUTPUT_DIR / "tfidf_matrix.npz"


def test_vectorizer_exists():
    assert VECTORIZER_PATH.exists()


def test_tfidf_matrix_exists():
    assert MATRIX_PATH.exists()


def test_vectorizer_loads():
    vectorizer = joblib.load(VECTORIZER_PATH)
    assert vectorizer is not None


def test_tfidf_matrix_loads():
    matrix = sp.load_npz(MATRIX_PATH)
    assert matrix.shape[0] > 0
    assert matrix.shape[1] > 0


def test_tfidf_matrix_has_expected_rows():
    matrix = sp.load_npz(MATRIX_PATH)
    assert matrix.shape[0] == 2548


def test_tfidf_matrix_contains_values():
    matrix = sp.load_npz(MATRIX_PATH)
    assert matrix.nnz > 0