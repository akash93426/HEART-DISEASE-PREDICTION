
from pathlib import Path
import pandas as pd

# Project folder
project_folder = Path(__file__).resolve().parent

# Input dataset
input_file = project_folder / "data" / "Heart_disease dataset.xlsx"

# Output cleaned dataset
output_file = project_folder / "data" / "heart_disease_cleaned_new.csv"

# Load the original dataset
df = pd.read_excel(input_file)

print("Original dataset shape:", df.shape)

print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:", df.duplicated().sum())

# Convert invalid zero values to missing values
# These columns should not contain zero for a valid measurement
for column in ["RestingBP", "Cholesterol"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df.loc[df[column] == 0, column] = pd.NA

# Display missing values created by cleaning
print("\nMissing values after identifying invalid zeros:")
print(df[["RestingBP", "Cholesterol"]].isnull().sum())

# Fill missing values using the median of each column
# This preserves the dataset's row count
for column in ["RestingBP", "Cholesterol"]:
    df[column] = df[column].fillna(df[column].median())

# Save to a NEW CSV file
df.to_csv(output_file, index=False)

print("\nCleaning completed successfully!")
print("Cleaned dataset shape:", df.shape)
print("Saved file:", output_file)
print("\nFirst five rows:")
print(df.head())

