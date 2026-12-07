
import pandas as pd
import numpy as np
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

print("TED TALK RECOMMENDATION SYSTEM")
print("--------------------------------")

# Load project files
df = pd.read_csv("vectorization_output/talk_metadata.csv")
tfidf_matrix = load_npz("vectorization_output/tfidf_matrix.npz")

print("Total TED Talks:", len(df))

# Calculate similarity for sample talks
sample_size = min(100, len(df))
sample_matrix = tfidf_matrix[:sample_size]

similarity = cosine_similarity(sample_matrix)

# Precision@5 and Recall@5 require relevance labels.
# Here, use an illustrative relevance rule based on similarity >= 0.10.
precisions = []
recalls = []
ndcg_scores = []
diversity_scores = []

for i in range(sample_size):
    scores = similarity[i].copy()
    scores[i] = -1

    top_indices = np.argsort(scores)[-5:][::-1]
    top_scores = scores[top_indices]

    relevant = scores >= 0.10
    relevant[i] = False

    hits = relevant[top_indices].sum()
    total_relevant = relevant.sum()

    precision = hits / 5
    recall = hits / total_relevant if total_relevant else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    ideal = np.sort(scores[relevant])[-5:][::-1]
    dcg = np.sum((2 ** top_scores - 1) / np.log2(np.arange(2, 7)))
    idcg = np.sum((2 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2)))
    ndcg = dcg / idcg if idcg > 0 else 0

    diversity = 1 - np.mean([
        cosine_similarity(
            tfidf_matrix[top_indices[j]],
            tfidf_matrix[top_indices[k]]
        )[0, 0]
        for j in range(5) for k in range(j + 1, 5)
    ])

    precisions.append(precision)
    recalls.append(recall)
    ndcg_scores.append(ndcg)
    diversity_scores.append(diversity)

avg_precision = np.mean(precisions)
avg_recall = np.mean(recalls)
avg_f1 = (
    2 * avg_precision * avg_recall /
    (avg_precision + avg_recall)
    if avg_precision + avg_recall else 0
)

# Dataset coverage from the sample recommendations
recommended_indices = set()
for i in range(sample_size):
    scores = similarity[i].copy()
    scores[i] = -1
    recommended_indices.update(np.argsort(scores)[-5:])

coverage = len(recommended_indices) / len(df) * 100

print("\nEVALUATION RESULTS")
print("-------------------")
print(f"Precision@5: {avg_precision:.3f}")
print(f"Recall@5: {avg_recall:.3f}")
print(f"F1-Score: {avg_f1:.3f}")
print(f"NDCG@5: {np.mean(ndcg_scores):.3f}")
print(f"Coverage: {coverage:.2f}%")
print(f"Diversity: {np.mean(diversity_scores):.3f}")
print("\nMetrics evaluation completed successfully!")

