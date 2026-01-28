from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Features
x = np.array([[1], [2], [3], [4]])
# Labels
y = np.array([40, 60, 70, 80])

# Initialize and fit
model = RandomForestClassifier(n_estimators=100)
model.fit(x, y)

# Predict
result = model.predict([[5]])
print(result)
