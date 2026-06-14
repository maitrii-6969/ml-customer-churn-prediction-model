
# Human Action Detection Project
# Dataset: Use Kaggle dataset "Human Activity Recognition (HAR)"
# Place dataset files in folder 'har_dataset'

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# 1. Load Dataset
# Example assumes a CSV file (modify path if needed)
data = pd.read_csv('har_dataset.csv')

print("First 5 rows:")
print(data.head())

print("\nDataset Info:")
print(data.info())

# 2. Handle missing values
data = data.dropna()

# 3. Encode target labels
# Assuming last column is activity label
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

le = LabelEncoder()
y = le.fit_transform(y)

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Model Training
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# 7. Prediction
y_pred = model.predict(X_test)

# 8. Evaluation
acc = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", acc)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 9. Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()

# 10. Save Model
import pickle
with open('human_action_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved as human_action_model.pkl")
