from sklearn.linear_model import ElasticNet
from sklearn.feature_selection import RFE
from sklearn.datasets import make_regression

#----------------------------------------------------------------------------------------
# 1. Generate sample data
#----------------------------------------------------------------------------------------
X, y = make_regression(n_samples=100, n_features=20, n_informative=5, random_state=2026)

#----------------------------------------------------------------------------------------
# 2. Define the base Elastic Net model
# alpha: total penalty, l1_ratio: 1.0 is Lasso, 0 is Ridge
#----------------------------------------------------------------------------------------
base_model = ElasticNet(alpha=0.1, l1_ratio=0.5)

#----------------------------------------------------------------------------------------
# 3. Use RFE to recursively remove features
# n_features_to_select: how many features you want to keep
# step: how many features to remove at each iteration
#----------------------------------------------------------------------------------------
selector = RFE(estimator=base_model, n_features_to_select=5, step=1)
selector = selector.fit(X, y)

#----------------------------------------------------------------------------------------
# 4. Results
#----------------------------------------------------------------------------------------
print(f"Selected Features: {selector.support_}")
print(f"Feature Ranking: {selector.ranking_}")
