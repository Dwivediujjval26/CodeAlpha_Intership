import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# ---------------------------
# 1. Load Data
# ---------------------------
df = pd.read_csv("car data.csv")

print(df.head())

# ---------------------------
# 2. Feature Engineering
# ---------------------------
# Car age from year
df['Car_Age'] = 2025 - df['Year']

# Drop unnecessary columns
df.drop(['Car_Name','Year'], axis=1, inplace=True)

# ---------------------------
# 3. Encoding categorical
# ---------------------------
cat_cols = ['Fuel_Type','Selling_type','Transmission']

df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# ---------------------------
# 4. EDA
# ---------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True)
plt.show()

# ---------------------------
# 5. Split Data
# ---------------------------
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 6. Model Comparison
# ---------------------------
lr = LinearRegression()
rf = RandomForestRegressor()

lr.fit(X_train,y_train)
rf.fit(X_train,y_train)

lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

print("Linear R2:", r2_score(y_test, lr_pred))
print("RF R2:", r2_score(y_test, rf_pred))

# ---------------------------
# 7. Hyperparameter Tuning
# ---------------------------
params = {
    'n_estimators':[200,300],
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

# ---------------------------
# 8. Final Evaluation
# ---------------------------
pred = best_model.predict(X_test)

print("\nFinal Model Performance")
print("R2 Score:", r2_score(y_test,pred))
print("MAE:", mean_absolute_error(y_test,pred))

# ---------------------------
# 9. Feature Importance
# ---------------------------
importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind='barh',
    title="Feature Importance"
)
plt.show()
