import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("churn.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# -------------------
# CLEANING
# -------------------
df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.fillna(df["TotalCharges"].median(), inplace=True)

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# -------------------
# EDA
# -------------------

# Churn distribution
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.show()

# Monthly charges vs churn
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.show()

# Correlation
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.show()

# -------------------
# FEATURE SELECTION
# -------------------

features = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService"]

# Encode categorical
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

for col in ["Contract", "InternetService"]:
    df[col] = le.fit_transform(df[col])

X = df[features]
y = df["Churn"]

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
pickle.dump(model, open("model.pkl", "wb"))

# Save feature names
import json
with open("features.json", "w") as f:
    json.dump(features, f)