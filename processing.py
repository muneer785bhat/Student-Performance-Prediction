
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("student_data.csv")

# Inspect dataset
print(df.head())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicates:")
print(df.duplicated().sum())

# Fill missing numerical values with their mean

df["Attendance"] = df["Attendance"].fillna(
    df["Attendance"].mean()
)

print(df.isnull().sum())



from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df["Result"] = encoder.fit_transform(df["Result"])

print(df["Result"].unique())

# Independent variables (Input Features)
X = df[[
    "Attendance",
    "Study_Hours",
    "Previous_Marks"
]]

# Dependent variable (Target)
y = df["Result"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
