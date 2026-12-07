
import numpy as np
from scipy.sparse import load_npz, csr_matrix, save_npz
import os

# Load original similarity matrix
input_file = "vectorization_output/similarity_matrix.npz"

matrix = load_npz(input_file).tocsr()

print("Original shape:", matrix.shape)

# Store only top 20 similar talks
rows = []
cols = []
values = []

for i in range(matrix.shape[0]):

    start = matrix.indptr[i]
    end = matrix.indptr[i + 1]

    row_indices = matrix.indices[start:end]
    row_values = matrix.data[start:end]

    # Remove self-similarity
    mask = row_indices != i
    row_indices = row_indices[mask]
    row_values = row_values[mask]

    # Select top 20
    top = np.argsort(row_values)[-20:]

    for j in top:
        if row_values[j] > 0:
            rows.append(i)
            cols.append(row_indices[j])
            values.append(row_values[j])

# Create reduced sparse matrix
reduced = csr_matrix(
    (np.array(values, dtype=np.float32),
     (rows, cols)),
    shape=matrix.shape
)

# Save compressed file
output_file = "vectorization_output/similarity_top20.npz"

save_npz(output_file, reduced, compressed=True)

print("Reduced shape:", reduced.shape)
print("Stored similarity values:", reduced.nnz)

print("New file size:",
      round(os.path.getsize(output_file) / (1024 * 1024), 2),
      "MB")

print("Top 20 similarity matrix saved successfully!")
