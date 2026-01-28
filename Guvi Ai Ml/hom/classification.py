from sklearn.svm import SVC # Import Support Vector Classifier (SVC), a machine learning algorithm
from sklearn.model_selection import train_test_split # Import function to split the dataset into training and testing sets
from sklearn.metrics import accuracy_score# Import function to calculate accuracy of the model


#----------------------------------------------------------------------------------------
# Sample dataset
#----------------------------------------------------------------------------------------
X = [[1,2], [2,3], [3,3], [2,1], [3,2], [4,3]]
y = [0, 0, 1, 0, 1, 1]

#----------------------------------------------------------------------------------------
# Split data
#----------------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

#----------------------------------------------------------------------------------------
# Create SVM model
#----------------------------------------------------------------------------------------
model = SVC(kernel='linear')

#----------------------------------------------------------------------------------------
# Train model
#----------------------------------------------------------------------------------------
model.fit(X_train, y_train)

#----------------------------------------------------------------------------------------
# Predict
#----------------------------------------------------------------------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))