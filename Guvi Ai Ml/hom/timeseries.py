# Import NumPy library for numerical operations and array handling
import numpy as np

# Import LinearRegression model used for predicting continuous values
from sklearn.linear_model import LinearRegression

#----------------------------------------------------------------------------------------
# Time series data (example)
#----------------------------------------------------------------------------------------
data = [10, 12, 13, 15, 18, 20]

#----------------------------------------------------------------------------------------
# Create time steps
#----------------------------------------------------------------------------------------
X = np.array(range(len(data))).reshape(-1, 1)
y = np.array(data)

#----------------------------------------------------------------------------------------
# Train model
#----------------------------------------------------------------------------------------
model = LinearRegression()
model.fit(X, y)

#----------------------------------------------------------------------------------------
# Predict next value
#----------------------------------------------------------------------------------------
next_time = np.array([[len(data)]])
prediction = model.predict(next_time)

print("Predicted next value:", round(prediction[0], 2))