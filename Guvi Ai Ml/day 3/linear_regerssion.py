from sklearn.linear_model import LinearRegression
import numpy as np
x = np.array([[1] ,[2], [3], [4]])
y = np.array([40, 60, 70, 80])
model = LinearRegression()
model.fit(x,y)
result = model.predict([[5]])
print(result)