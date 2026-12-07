# 🎤 Personalized TED Talks Recommendation System Using Machine Learning

## 📌 Project Overview

The Personalized TED Talks Recommendation System is a machine learning-based application that recommends TED Talks to users based on their interests and preferences.

The system uses Content-Based Filtering with TF-IDF vectorization and Cosine Similarity to identify talks with similar content and provide personalized recommendations.

## 🎯 Objectives

- Recommend TED Talks based on user interests.
- Analyze TED Talks datasets.
- Extract meaningful features from talk titles, descriptions, tags and transcripts.
- Build an efficient recommendation engine.
- Evaluate recommendation performance.
- Develop an interactive web application using Streamlit.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Matplotlib
- Seaborn
- Streamlit
- Git and GitHub

## ⚙️ Project Modules

### Module 1: Data Collection and Preprocessing
- Load the TED Talks dataset.
- Handle missing values.
- Remove duplicate records.
- Clean textual data.

### Module 2: Exploratory Data Analysis and Feature Engineering
- Analyze TED Talks information.
- Extract important features.
- Perform tag frequency analysis.
- Prepare data for recommendation.

### Module 3: Feature Vectorization
- Apply TF-IDF vectorization.
- Convert textual information into numerical vectors.
- Calculate cosine similarity between TED Talks.

### Module 4: Recommendation Engine
- Implement Content-Based Filtering.
- Explore Collaborative Filtering.
- Develop a Hybrid Recommendation approach.
- Generate personalized TED Talk recommendations.

### Module 5: Model Evaluation
Evaluate recommendation performance using:
- Precision@K
- Recall@K
- NDCG@K
- Mean Average Precision (MAP)

### Module 6: Streamlit Deployment
- Develop an interactive web application.
- Allow users to explore TED Talks.
- Display recommended talks.
- Provide a user-friendly interface.

### Module 7: Testing and Documentation
- Perform dataset testing.
- Perform recommendation model testing.
- Test dashboard functionality.
- Maintain project documentation.

## 📂 Project Structure

```text
Personalized-TED-Talks-Recommendation-System/
│
├── data/
├── feature_output/
├── vectorization_output/
├── recommendation/
├── module5_evaluation/
├── dashboard/
├── tests/
│
├── vectorization.py
├── similarity.py
├── Milestone2-feature_engineering.py
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

*Note: Folder and file names should match the actual uploaded repository.*

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/challakolusuPadmapriya/Personalized-TED-Talks-Recommendation-System-.git
```

### 2. Navigate to the project directory

```bash
cd Personalized-TED-Talks-Recommendation-System-
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run dashboard/dashboard.py
```

## 📊 Recommendation Technique

**Content-Based Filtering**

The primary recommendation technique uses:

1. TF-IDF (Term Frequency-Inverse Document Frequency)
2. Cosine Similarity

The system compares textual features of TED Talks and recommends talks with similar content.

## 📈 Evaluation Metrics

| Metric | Purpose |
|---|---|
| Precision@K | Measures recommendation relevance |
| Recall@K | Measures relevant items retrieved |
| NDCG@K | Measures ranking quality |
| MAP | Measures average precision |

## 🌟 Expected Outcome

The application helps users discover relevant TED Talks based on their interests and provides an interactive recommendation experience.

## 👩‍💻 Author

**Challakolusu Padma Priya**

B.Tech – Computer Science and Engineering

NBKR Institute of Science and Technology

## 📜 License

This project is licensed under the MIT License.
