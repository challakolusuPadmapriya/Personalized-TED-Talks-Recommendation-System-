from pathlib import Path
import pandas as pd
import scipy.sparse as sp

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "vectorization_output" / "talk_metadata.csv"
MATRIX_PATH = BASE_DIR / "vectorization_output" / "similarity_matrix.npz"


def load_data():
    return pd.read_csv(DATA_PATH)


def load_similarity():
    return sp.load_npz(MATRIX_PATH)


def get_recommendations(title, top_n=5):
    df = load_data()
    similarity = load_similarity()

    matches = df.index[
        df["title"].astype(str).str.strip() == title.strip()
    ].tolist()

    if not matches:
        return pd.DataFrame()

    index = matches[0]

    scores = similarity.getrow(index).toarray().flatten()

    ranked_indices = scores.argsort()[::-1]

    recommended_indices = [
        i for i in ranked_indices if i != index
    ][:top_n]

    return df.iloc[recommended_indices].copy()


def test_recommendation_files_exist():
    assert DATA_PATH.exists()
    assert MATRIX_PATH.exists()


def test_recommendation_data_loads():
    df = load_data()
    assert len(df) > 0


def test_similarity_matrix_matches_dataset():
    df = load_data()
    similarity = load_similarity()

    assert similarity.shape == (len(df), len(df))


def test_recommendations_are_generated():
    df = load_data()
    title = df.iloc[0]["title"]

    recommendations = get_recommendations(title, 5)

    assert len(recommendations) == 5


def test_selected_talk_not_recommended():
    df = load_data()
    title = df.iloc[0]["title"]

    recommendations = get_recommendations(title, 5)

    assert title not in recommendations["title"].values


def test_invalid_talk_returns_empty_result():
    recommendations = get_recommendations(
        "This TED Talk Does Not Exist 12345"
    )

    assert recommendations.empty