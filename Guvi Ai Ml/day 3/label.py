import numpy as np
from sklearn.semi_supervised import LabelPropagation

# 1. Prepare Data: X contains coordinates, y contains labels (0 or 1)
# -1 represents an unlabeled data point
X = np.array([[1, 1], [2, 1], [3, 2], [5, 5], [6, 5], [7, 6]])
y = np.array([0, 0, 1, -1, -1, -1]) 

# 2. Initialize and train the Label Propagation model
# 'knn' kernel uses nearest neighbors to propagate labels
model = LabelPropagation(kernel='knn', n_neighbors=2)
model.fit(X, y)

# 3. Retrieve the "transduced" labels (predictions for all points)
predicted_labels = model.transduction_

print(f"Original labels: {y}")
print(f"Predicted labels: {predicted_labels}")
