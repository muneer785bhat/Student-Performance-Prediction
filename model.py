
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("student_data.csv")

# Encode target
df["Result"] = df["Result"].map({
    "Fail": 0,
    "Pass": 1
})

# Input and target
X = df[["Attendance", "Study_Hours", "Previous_Marks"]]
y = df["Result"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict for a new student

new_student = pd.DataFrame(
    [[85, 6, 75]],
    columns=["Attendance", "Study_Hours", "Previous_Marks"]
)

# Scale the new student's data
new_student_scaled = scaler.transform(new_student)

# Predict result
prediction = model.predict(new_student_scaled)

# Predict probability
probability = model.predict_proba(new_student_scaled)

if prediction[0] == 1:
    print("\nPredicted Result: PASS")
else:
    print("\nPredicted Result: FAIL")

print("Pass Probability:", probability[0][1] * 100, "%")
import joblib

# Save trained model
joblib.dump(model, "student_model.pkl")

# Save scaler
joblib.dump(scaler, "student_scaler.pkl")

print("Model saved successfully!")
print("Scaler saved successfully!")