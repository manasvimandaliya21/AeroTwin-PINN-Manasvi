
import numpy as np
import pandas as pd
from pathlib import Path


# Find the main project folder
project_folder = Path(__file__).resolve().parents[2]


# Locate the generated dataset
input_file = project_folder / "data" / "processed" / "temperature_data.csv"


# Load the dataset
data = pd.read_csv(input_file)


print("AeroTwin - Data Preprocessing")
print("--------------------------------")

print("\nOriginal dataset shape:")
print(data.shape)


# Check required columns
required_columns = [
    "x", "y", "z", "time", "temperature"
]

if not all(column in data.columns for column in required_columns):
    raise ValueError("Required dataset columns are missing!")


# Keep only the required columns
data = data[required_columns].copy()


# Convert columns into numeric values
for column in required_columns:
    data[column] = pd.to_numeric(
        data[column], errors="coerce"
    )


# Remove missing values
missing_before = data.isnull().sum().sum()

data = data.dropna()


# Remove duplicate records
duplicates_before = data.duplicated().sum()

data = data.drop_duplicates()


# Remove invalid numerical values
finite_rows = np.isfinite(data[required_columns]).all(axis=1)
data = data[finite_rows]


# Validate coordinate and time ranges
valid_rows = (
    data["x"].between(0, 1)
    & data["y"].between(0, 1)
    & data["z"].between(0, 1)
    & data["time"].between(0, 10)
    & data["temperature"].between(300, 400)
)

data = data[valid_rows].copy()


# Shuffle dataset reproducibly
data = data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# Split into training and testing data
split_index = int(len(data) * 0.80)

train_data = data.iloc[:split_index].copy()
test_data = data.iloc[split_index:].copy()


# Save processed datasets
output_folder = project_folder / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

train_file = output_folder / "train_data.csv"
test_file = output_folder / "test_data.csv"

train_data.to_csv(train_file, index=False)
test_data.to_csv(test_file, index=False)


# Display preprocessing results
print("\nMissing values removed:", missing_before)
print("Duplicate records removed:", duplicates_before)

print("\nFinal dataset shape:", data.shape)

print("\nTraining dataset:", train_data.shape)
print("Testing dataset:", test_data.shape)

print("\nMissing values after preprocessing:")
print(data.isnull().sum())

print("\nTraining and testing datasets saved successfully!")

print("\nTraining file:", train_file)
print("Testing file:", test_file)
