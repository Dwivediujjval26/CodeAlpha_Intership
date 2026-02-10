import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# -------------------------------
# 1. Load CSV
# -------------------------------
df = pd.read_csv("Iris.csv")

print("Dataset Preview:")
print(df.head())

# -------------------------------
# 2. Drop Id column (not useful)
# -------------------------------
df = df.drop("Id", axis=1)

# -------------------------------
# 3. EDA
# -------------------------------
sns.pairplot(df, hue="Species")
plt.show()

# Correlation heatmap
sns.heatmap(df.drop("Species", axis=1).corr(), annot=True)
plt.show()

# -------------------------------
# 4. Encode Target
# -------------------------------
le = LabelEncoder()
df['Species'] = le.fit_transform(df['Species'])

# -------------------------------
# 5. Split Data
# -------------------------------
X = df.drop("Species", axis=1)
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6. Pipeline
# -------------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier())
])

# -------------------------------
# 7. Hyperparameter Tuning
# -------------------------------
params = {
    "rf__n_estimators":[100,200,300],
    "rf__max_depth":[None,5,10]
}

grid = GridSearchCV(pipe, params, cv=5)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)

# -------------------------------
# 8. Evaluation
# -------------------------------
pred = grid.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, pred))

# Confusion Matrix
cm = confusion_matrix(y_test, pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# -------------------------------
# 9. Feature Importance
# -------------------------------
model = grid.best_estimator_.named_steps['rf']

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind="barh",
    title="Feature Importance"
)
plt.show()
