from pathlib import Path
import scipy.sparse as sp
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MATRIX_PATH = BASE_DIR / "vectorization_output" / "similarity_matrix.npz"


def test_similarity_matrix_exists():
    assert MATRIX_PATH.exists()


def test_similarity_matrix_not_empty():
    assert MATRIX_PATH.stat().st_size > 0


def test_similarity_matrix_loads():
    matrix = sp.load_npz(MATRIX_PATH)
    assert matrix is not None


def test_similarity_matrix_has_valid_shape():
    matrix = sp.load_npz(MATRIX_PATH)
    assert matrix.shape[0] > 0
    assert matrix.shape[1] > 0


def test_similarity_matrix_is_square():
    matrix = sp.load_npz(MATRIX_PATH)
    assert matrix.shape[0] == matrix.shape[1]


def test_similarity_values_are_valid():
    matrix = sp.load_npz(MATRIX_PATH)
    values = matrix.data

    assert np.isfinite(values).all()
    assert (values >= -1e-5).all()
    assert (values <= 1.00001).all()