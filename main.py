import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("creditcard.csv")

print("First 5 Rows")
print(df.head())

print("\nShape")
print(df.shape)

print("\nColumns")
print(df.columns)

print("\nInfo")
print(df.info())

print("\nDescription")
print(df.describe())

# ==========================
# Missing Values
# ==========================

print("\nMissing Values")
print(df.isnull().sum())

# ==========================
# Duplicate Rows
# ==========================

print("\nDuplicate Rows")
print(df.duplicated().sum())

# Remove Duplicate Rows
df = df.drop_duplicates()

print("\nNew Shape")
print(df.shape)

# ==========================
# Class Distribution
# ==========================

print("\nFraud vs Normal")
print(df["Class"].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(x="Class", data=df)
plt.title("Fraud vs Normal Transactions")
plt.show()

# ==========================
# Features and Target
# ==========================

X = df.drop("Class", axis=1)
y = df["Class"]

print("\nX Shape:", X.shape)
print("Y Shape:", y.shape)

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nX Train:", X_train.shape)
print("X Test:", X_test.shape)
print("Y Train:", y_train.shape)
print("Y Test:", y_test.shape)

# ==========================
# SMOTE
# ==========================

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nBefore SMOTE")
print(y_train.value_counts())

print("\nAfter SMOTE")
print(y_train_smote.value_counts())

# ==========================
# Feature Scaling
# ==========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

# ==========================
# Logistic Regression
# ==========================

lr = LogisticRegression(max_iter=1000, random_state=42)

lr.fit(X_train_scaled, y_train_smote)

y_pred = lr.predict(X_test_scaled)

print("\nLogistic Regression Accuracy")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ==========================
# Grid Search Random Forest
# ==========================

parameters = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    parameters,
    cv=3,
    scoring="accuracy"
)

grid.fit(X_train_smote, y_train_smote)

print("\nBest Parameters")
print(grid.best_params_)

best_rf = grid.best_estimator_

# ==========================
# Random Forest
# ==========================

rf_pred = best_rf.predict(X_test)

print("\nRandom Forest Accuracy")
print(accuracy_score(y_test, rf_pred))

print("\nRandom Forest Confusion Matrix")
print(confusion_matrix(y_test, rf_pred))

print("\nRandom Forest Classification Report")
print(classification_report(y_test, rf_pred))

# ==========================
# Final Comparison
# ==========================

print("\n===========================")
print("FINAL RESULT")
print("===========================")

print("Logistic Regression Accuracy:",
      accuracy_score(y_test, y_pred))

print("Random Forest Accuracy:",
      accuracy_score(y_test, rf_pred))