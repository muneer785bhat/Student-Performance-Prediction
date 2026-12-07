
import pandas as pd
import numpy as np

# Reproducible random data
np.random.seed(42)

# Generate 500 students
students = 500

# Generate input features
attendance = np.random.randint(30, 101, students)
study_hours = np.random.randint(1, 9, students)
previous_marks = np.random.randint(20, 101, students)

# Generate a score for demonstration
performance_score = (
    attendance * 0.35
    + study_hours * 5
    + previous_marks * 0.30
)

# Convert score into Pass or Fail
result = np.where(performance_score >= 65, "Pass", "Fail")

# Create DataFrame
df = pd.DataFrame({
    "Attendance": attendance,
    "Study_Hours": study_hours,
    "Previous_Marks": previous_marks,
    "Result": result
})

# Save dataset
df.to_csv("student_data.csv", index=False)

print("Dataset created successfully!")
print(df.head())
print("\nDataset shape:", df.shape)