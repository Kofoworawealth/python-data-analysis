# ===============================
# Assignment: Data Analysis with Pandas & Matplotlib
# ===============================

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ===============================
# Task 1: Load and Explore the Dataset
# ===============================

try:
    # Load Iris dataset (can be replaced with your own CSV dataset)
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame
    df['species'] = df['target'].map(dict(enumerate(iris_data.target_names)))  # Add species name column
    
    print("✅ Dataset loaded successfully!\n")
    
    # Display first few rows
    print("🔹 First 5 rows of the dataset:")
    print(df.head(), "\n")
    
    # Check data info
    print("🔹 Dataset Info:")
    print(df.info(), "\n")
    
    # Check for missing values
    print("🔹 Missing Values:")
    print(df.isnull().sum(), "\n")
    
    # Clean missing values (if any)
    df = df.dropna()

except FileNotFoundError:
    print("❌ File not found. Please provide a valid dataset path.")

# ===============================
# Task 2: Basic Data Analysis
# ===============================

# Summary statistics
print("🔹 Basic Statistics:")
print(df.describe(), "\n")

# Group by species and calculate mean of features
group_means = df.groupby("species").mean()
print("🔹 Mean values by Species:")
print(group_means, "\n")

# Interesting finding (example)
print("💡 Observation: Iris-virginica generally has the largest petal and sepal measurements.\n")

# ===============================
# Task 3: Data Visualization
# ===============================

# 1. Line Chart (trends across rows, just as an example)
plt.figure(figsize=(8,5))
df.groupby("species")["sepal length (cm)"].mean().plot(kind="line", marker="o")
plt.title("Average Sepal Length per Species")
plt.xlabel("Species")
plt.ylabel("Sepal Length (cm)")
plt.grid(True)
plt.show()

# 2. Bar Chart (comparison)
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution)
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (relationship)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ===============================
# End of Assignment
# ===============================

print("✅ Assignment Completed Successfully!")
