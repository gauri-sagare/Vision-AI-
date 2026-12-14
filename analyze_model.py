import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("training_data.csv")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Save feature names (angles)
feature_names = X.columns

# -----------------------------
# 2. Encode labels
# -----------------------------
le = LabelEncoder()
y = le.fit_transform(y)
class_names = le.classes_

# -----------------------------
# 3. Train/Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Scale features
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 5. Train model
# -----------------------------
model = RandomForestClassifier(n_estimators=300)
model.fit(X_train, y_train)

# -----------------------------
# 6. Evaluate
# -----------------------------
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("Train Accuracy:", train_acc * 100)
print("Test Accuracy:", test_acc * 100)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=class_names))

# -----------------------------
# 7. Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_test_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# -----------------------------
# 8. Feature Importance
# -----------------------------
importances = model.feature_importances_

indices = np.argsort(importances)[::-1]

plt.figure()
plt.title("Feature Importance (Angles)")
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), feature_names[indices], rotation=90)
plt.show()

# -----------------------------
# 9. Save model
# -----------------------------
joblib.dump(model, "pose_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

print("\nModel saved successfully!")