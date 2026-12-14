
from pathlib import Path
import pandas as pd

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

old_file = data_folder / "heart_disease_cleaned.csv"
new_file = data_folder / "heart_disease_cleaned_new.csv"

old_df = pd.read_csv(old_file)
new_df = pd.read_csv(new_file)

print("OLD DATASET SHAPE:", old_df.shape)
print("NEW DATASET SHAPE:", new_df.shape)

print("\nMissing values in old dataset:")
print(old_df.isnull().sum())

print("\nMissing values in new dataset:")
print(new_df.isnull().sum())
print("\nComparing values in each column:")

for column in old_df.columns:
    if column not in new_df.columns:
        print(f"{column}: Missing from new dataset")
        continue

    old_values = old_df[column].astype(str).reset_index(drop=True)
    new_values = new_df[column].astype(str).reset_index(drop=True)

    differences = old_values != new_values

    print(f"{column}: {differences.sum()} differing rows")

print("\nComparison completed.")

