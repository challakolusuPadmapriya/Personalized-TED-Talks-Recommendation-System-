import io
from pathlib import Path

import requests
from scipy.sparse import load_npz
import zipfile
import streamlit as st
import pandas as pd
import numpy as np
from scipy.sparse import load_npz

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)

st.markdown("""
<div class="hero">
   
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3>🎯 Personalized</h3>
        <p>Find talks based on your interests.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3>🧠 Smart Recommendations</h3>
        <p>Discover similar talks using Machine Learning.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h3>🌟 Explore Ideas</h3>
        <p>Discover inspiring ideas from TED speakers.</p>
    </div>
    """, unsafe_allow_html=True)
st.markdown("""
    <h2 style="text-align:center;color:#e62b1e;">
    🔐 Welcome to TED Talks
    </h2>
    <p style="text-align:center;">
    Login or create an account to explore inspiring talks.
    </p>
    """, unsafe_allow_html=True)
st.markdown("""
<div style="
    background: linear-gradient(120deg, #ef3825, #ff7043, #92278f);
    padding: 45px 25px;
    border-radius: 22px;
    text-align: center;
    color: white;
    margin-bottom: 25px;
">

<h1 style="color:white; font-size:42px;">
🎤 Ideas Worth Spreading
</h1>

<h3 style="color:white;">
Personalized TED Talks Recommendation System
</h3>

<p style="color:white; font-size:18px;">
Discover inspiring ideas | Explore new topics | Learn something amazing
</p>

</div>
""", unsafe_allow_html=True)
# =====================================
# 3. LOGIN / SIGN UP PAGE
# =====================================

# Initialize session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "users" not in st.session_state:
    st.session_state.users = {}

if not st.session_state.logged_in:


    login_tab, signup_tab = st.tabs(["Login", "Sign Up"])

    # LOGIN SECTION
    with login_tab:
        st.write("Login to continue")

        login_email = st.text_input(
            "Email Address",
            key="login_email"
        )

        login_password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", key="login_button"):

            if (login_email in st.session_state.users and
                st.session_state.users[login_email] == login_password):

                st.session_state.logged_in = True
                st.success("Login successful!")
                st.rerun()

            else:
                st.error("Invalid email or password. Please sign up first.")

    # SIGN UP SECTION
    with signup_tab:
        st.write("Create a new account")

        signup_email = st.text_input(
            "Enter Email",
            key="signup_email"
        )

        signup_password = st.text_input(
            "Create Password",
            type="password",
            key="signup_password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="confirm_password"
        )

        if st.button("Sign Up", key="signup_button"):

            if not signup_email or not signup_password:
                st.error("Please fill in all fields.")

            elif signup_password != confirm_password:
                st.error("Passwords do not match.")

            elif signup_email in st.session_state.users:
                st.error("Account already exists.")

            else:
                st.session_state.users[signup_email] = signup_password
                st.success("Account created! Please login.")

    st.stop()


# =====================================
# LOGIN SUCCESSFUL - MAIN APPLICATION
# =====================================

st.sidebar.success("You are logged in!")

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

# -------------------------------
# LOAD DATA
# -------------------------------
# -------------------------------
# LOAD DATA
# -------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    BASE_DIR / "vectorization_output" / "talk_metadata.csv"
)

SIMILARITY_PATH = (
    BASE_DIR / "vectorization_output" / "similarity_matrix.npz"
)


@st.cache_data
def load_talks():

    if not METADATA_PATH.exists():
        st.error("TED Talks metadata file not found!")
        st.stop()

    return pd.read_csv(METADATA_PATH)


@st.cache_resource
def load_similarity():

    if not SIMILARITY_PATH.exists():
        st.error("Similarity matrix file not found!")
        st.stop()

    return load_npz(SIMILARITY_PATH)


# Load project files

talks = load_talks()

similarity_matrix = load_similarity()

st.success("TED Talks dataset loaded successfully!")

# -------------------------------
# CHECK DATA
# -------------------------------
if len(talks) != similarity_matrix.shape[0]:
    st.error("Metadata and similarity matrix dimensions do not match.")
    st.stop()

# Find available columns
def find_column(possible_names):
    for name in possible_names:
        if name in talks.columns:
            return name
    return None

title_col = find_column(["title", "name"])
speaker_col = find_column(["main_speaker", "speaker"])
tags_col = find_column(["tags"])
description_col = find_column(["description"])
url_col = find_column(["url"])

if not title_col:
    st.error("Title column is missing from metadata.")
    st.stop()

if not tags_col:
    st.error("Tags column is missing from metadata.")
    st.stop()
  
# -------------------------------
# USER INPUT
# -------------------------------
st.sidebar.header("🎯 Your Preferences")

talk_titles = talks[title_col].fillna("").astype(str).tolist()

selected_talk = st.sidebar.selectbox(
    "Select a TED Talk you liked",
    talk_titles
)

all_tags = set()

for value in talks[tags_col].dropna():
    if isinstance(value, str):
        cleaned = value.strip("[]").replace("'", "").replace('"', "")
        for tag in cleaned.split(","):
            if tag.strip():
                all_tags.add(tag.strip())

selected_tags = st.sidebar.multiselect(
    "Select your preferred topics",
    sorted(all_tags)
)

top_n = st.sidebar.selectbox(
    "Number of recommendations",
    [5, 10, 20]
)

# -------------------------------
# RECOMMENDATION ENGINE
# -------------------------------
def recommend_talks(selected_title, selected_tags, number):
    matching = talks.index[
        talks[title_col].fillna("").astype(str) == selected_title
    ].tolist()

    if not matching:
        return pd.DataFrame()

    selected_index = matching[0]

    scores = similarity_matrix[selected_index].toarray().flatten()

    results = talks.copy()
    results["similarity_score"] = scores

    # Exclude the selected talk
    results = results.drop(index=selected_index)

    # Filter by preferred tags when selected
    if selected_tags:
        def matches_tags(value):
            if pd.isna(value):
                return False
            text = str(value).lower()
            return any(tag.lower() in text for tag in selected_tags)

        results = results[
            results[tags_col].apply(matches_tags)
        ]

    results = results.sort_values(
        "similarity_score",
        ascending=False
    )

    return results.head(number)

# -------------------------------
# DISPLAY RECOMMENDATIONS
# -------------------------------
if st.sidebar.button("Get Recommendations", type="primary"):

    recommendations = recommend_talks(
        selected_talk,
        selected_tags,
        top_n
    )

    st.subheader("🌟 Recommended TED Talks")

    if recommendations.empty:
        st.warning("No matching recommendations found. Try different topics.")
    else:
        for rank, (index, talk) in enumerate(
            recommendations.iterrows(), start=1
        ):
            with st.container(border=True):

                st.markdown(
                    f"### {rank}. {talk[title_col]}"
                )

                if speaker_col:
                    st.write(
                        f"🎤 **Speaker:** {talk[speaker_col]}"
                    )

                st.write(
                    f"🏷️ **Tags:** {talk[tags_col]}"
                )

                if description_col:
                    st.write(
                        f"📝 **Description:** {talk[description_col]}"
                    )

                st.write(
                    f"📊 **Similarity score:** "
                    f"{talk['similarity_score']:.3f}"
                )

                if url_col and pd.notna(talk[url_col]):
                    st.markdown(
                        f"[▶ Watch TED Talk]({talk[url_col]})"
                    )

                st.caption(
                    f"Recommended because it is similar to "
                    f"'{selected_talk}' based on content similarity."
                )

else:
    st.info(
        "Select a TED Talk and your preferred topics "
        "from the sidebar, then click Get Recommendations."
    )
