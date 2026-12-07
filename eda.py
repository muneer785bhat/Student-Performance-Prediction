
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("student_data.csv")

# Display first five records
print(df.head())

# Dataset dimensions
print("Shape:", df.shape)

# Dataset information
print(df.info())

# Statistical summary
print(df.describe())

# Check missing values
print(df.isnull().sum())



print(df["Result"].value_counts())

# Visualize results
sns.countplot(data=df, x="Result",
    hue  = "Result", 
    palette = {
    "Pass":"green",
    "Fail": "red"
},
legend = False)


plt.title("Student Pass and Fail Distribution")
plt.xlabel("Result")
plt.ylabel("Number of Students")

plt.show()

plt.scatter(
    df["Attendance"],
    df["Previous_Marks"]
)

plt.title("Attendance vs Previous Marks")
plt.xlabel("Attendance (%)")
plt.ylabel("Previous Marks")




plt.show()



sns.histplot(
    data=df,
    x="Study_Hours",
    bins=8,
    kde=True
)

plt.title("Distribution of Study Hours")
plt.xlabel("Study Hours per Day")

plt.show()




correlation = df[
    ["Attendance", "Study_Hours", "Previous_Marks"]
].corr()

print(correlation)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("Student Data Correlation")
plt.show()
