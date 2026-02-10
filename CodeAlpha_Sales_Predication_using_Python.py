# ==========================================
# ADVANCED SALES PREDICTION PROJECT
# ==========================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ----------------------------
# 1. Load Dataset
# ----------------------------
df = pd.read_csv("Advertising.csv")

print(df.head())

# ----------------------------
# 2. Drop useless index column
# ----------------------------
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# ----------------------------
# 3. Basic Info
# ----------------------------
print(df.describe())

# ----------------------------
# 4. EDA
# ----------------------------

# Correlation Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# Pairplot
sns.pairplot(df)
plt.show()

# ----------------------------
# 5. Feature & Target
# ----------------------------
X = df[['TV','Radio','Newspaper']]
y = df['Sales']

# ----------------------------
# 6. Train Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 7. Model Comparison
# ----------------------------
lr = LinearRegression()
rf = RandomForestRegressor()

lr.fit(X_train,y_train)
rf.fit(X_train,y_train)

lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

print("Linear R2:", r2_score(y_test, lr_pred))
print("RF R2:", r2_score(y_test, rf_pred))

# ----------------------------
# 8. Hyperparameter Tuning RF
# ----------------------------
params = {
    'n_estimators':[200,300,400],
    'max_depth':[5,10,None]
}

grid = GridSearchCV(
    RandomForestRegressor(),
    params,
    cv=5
)

grid.fit(X_train,y_train)

best_model = grid.best_estimator_

print("Best Params:", grid.best_params_)

# ----------------------------
# 9. Final Evaluation
# ----------------------------
pred = best_model.predict(X_test)

print("\nFinal Model Performance")
print("R2 Score:", r2_score(y_test,pred))
print("MAE:", mean_absolute_error(y_test,pred))

# ----------------------------
# 10. Residual Diagnostics
# ----------------------------
residuals = y_test - pred

sns.scatterplot(x=pred, y=residuals)
plt.axhline(0,color='red')
plt.title("Residual Plot")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.show()

# ----------------------------
# 11. Feature Importance
# ----------------------------
importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind='barh',
    title="Feature Importance"
)
plt.show()

# ----------------------------
# 12. Actual vs Predicted Plot
# ----------------------------
plt.scatter(y_test, pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted")
plt.show()
