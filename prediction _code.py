import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("diabetes.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

plt.figure(figsize=(6,4))
sns.countplot(x='Outcome', data=df)
plt.title("Diabetes Distribution")
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

plt.figure(figsize=(8,4))
sns.histplot(df['Glucose'], bins=30, kde=True)
plt.title("Glucose Distribution")
plt.show()

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nLogistic Regression")

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

print(
    "Accuracy:",
    accuracy_score(y_test, lr_pred)
)

print(
    classification_report(
        y_test,
        lr_pred
    )
)

print(
    confusion_matrix(
        y_test,
        lr_pred
    )
)

print("\nRandom Forest")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        rf_pred
    )
)

print(
    classification_report(
        y_test,
        rf_pred
    )
)

print(
    confusion_matrix(
        y_test,
        rf_pred
    )
)

importance = pd.Series(
    rf.feature_importances_,
    index=df.drop("Outcome", axis=1).columns
)

plt.figure(figsize=(10,5))

importance.sort_values(
    ascending=False
).plot(kind='bar')

plt.title("Feature Importance")
plt.ylabel("Importance Score")

plt.tight_layout()
plt.show()

print("\nProject Completed Successfully!")