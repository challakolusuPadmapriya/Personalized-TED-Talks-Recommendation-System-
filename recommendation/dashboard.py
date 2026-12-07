
import streamlit as st
import pandas as pd
from scipy.sparse import load_npz

# -------------------------------
# 1. Page Configuration
# -------------------------------
st.set_page_config(
    page_title="TED Talk Recommendation System",
    page_icon="🎤",
    layout="wide"
)

# -------------------------------
# 2. Load Saved Files
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv(
        "vectorization_output/talk_metadata.csv"
    )

    similarity = load_npz(
        "vectorization_output/similarity_matrix.npz"
    )

    return data, similarity


try:
    df, similarity_matrix = load_data()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# -------------------------------
# 3. Find Dataset Columns
# -------------------------------
def find_column(possible_names):
    for name in possible_names:
        if name in df.columns:
            return name
    return None

title_col = find_column(["title", "name"])
speaker_col = find_column(["main_speaker", "speaker"])
tags_col = find_column(["tags"])
description_col = find_column(["description"])
url_col = find_column(["url"])

if title_col is None:
    st.error("Title column is missing from talk_metadata.csv")
    st.stop()

if similarity_matrix.shape[0] != len(df):
    st.error("Similarity matrix and metadata have different sizes.")
    st.stop()

df = df.reset_index(drop=True)

# -------------------------------
# 4. Application Heading
# -------------------------------
st.title("🎤 Personalized TED Talk Recommendation System")

st.write(
    "Discover inspiring TED Talks based on your interests "
    "and previously liked talks."
)

st.divider()

# -------------------------------
# 5. User Input
# -------------------------------
st.sidebar.header("Your Preferences")

liked_talk = st.sidebar.selectbox(
    "Select a TED Talk you like:",
    df[title_col].fillna("Unknown").tolist()
)

user_tags = st.sidebar.text_input(
    "Enter your interested topics:",
    placeholder="Example: education, technology, art"
)

top_n = st.sidebar.slider(
    "Number of recommendations:",
    min_value=5,
    max_value=20,
    value=10
)

recommend = st.sidebar.button(
    "✨ Recommend TED Talks",
    use_container_width=True
)

# -------------------------------
# 6. Recommendation Function
# -------------------------------
def get_recommendations(liked_talk, user_tags, top_n):

    selected_index = df.index[
        df[title_col] == liked_talk
    ][0]

    scores = similarity_matrix[selected_index].toarray().flatten()

    # Exclude the selected talk
    scores[selected_index] = -1

    # Optional tag-based preference
    if user_tags.strip() and tags_col:
        tags = user_tags.lower().split(",")

        tag_scores = df[tags_col].fillna("").astype(str).apply(
            lambda value: sum(
                tag.strip() in value.lower()
                for tag in tags if tag.strip()
            )
        ).to_numpy()

        scores = scores + (
            0.1 * (tag_scores > 0)
        )

    recommended_indices = scores.argsort()[::-1][:top_n]

    results = df.iloc[recommended_indices].copy()
    results["similarity_score"] = scores[recommended_indices]

    return results

# -------------------------------
# 7. Display Recommendations
# -------------------------------
if recommend:

    results = get_recommendations(
        liked_talk,
        user_tags,
        top_n
    )

    st.subheader("🌟 Your Recommended TED Talks")

    st.caption(f"Because you liked: {liked_talk}")

    for number, (_, talk) in enumerate(results.iterrows(), 1):

        st.markdown(f"### {number}. {talk[title_col]}")

        if speaker_col:
            st.write(f"**Speaker:** {talk[speaker_col]}")

        if tags_col:
            st.write(f"**Tags:** {talk[tags_col]}")

        if description_col:
            st.write(f"**Description:** {talk[description_col]}")

        st.write(
            f"**Similarity Score:** "
            f"{talk['similarity_score']:.3f}"
        )

        if url_col and pd.notna(talk[url_col]):
            st.markdown(
                f"[▶ Watch TED Talk]({talk[url_col]})"
            )

        st.divider()

else:
    st.info(
        "Select your favourite TED Talk and click "
        "'Recommend TED Talks' to discover similar talks."
    )

st.caption("Powered by TF-IDF and Cosine Similarity")
