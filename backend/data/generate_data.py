
import numpy as np
import pandas as pd
from pathlib import Path


# Set random seed for reproducible results
np.random.seed(42)


# Number of data points
number_of_samples = 2500


# Generate random spatial coordinates
x = np.random.uniform(0, 1, number_of_samples)
y = np.random.uniform(0, 1, number_of_samples)
z = np.random.uniform(0, 1, number_of_samples)


# Generate random time values
t = np.random.uniform(0, 10, number_of_samples)


# Thermal diffusivity
alpha = 0.001


# Calculate temperature using the analytical heat equation
temperature = (
    300
    + 100
    * np.sin(np.pi * x)
    * np.sin(np.pi * y)
    * np.sin(np.pi * z)
    * np.exp(-alpha * 3 * np.pi**2 * t)
)


# Create dataset
data = pd.DataFrame({
    "x": x,
    "y": y,
    "z": z,
    "time": t,
    "temperature": temperature
})


# Find the main project folder
project_folder = Path(__file__).resolve().parents[2]


# Create output directory
output_folder = project_folder / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)


# Save dataset as CSV
output_file = output_folder / "temperature_data.csv"

data.to_csv(output_file, index=False)


# Display results
print("AeroTwin Temperature Dataset Generated")
print("--------------------------------------")

print("\nFirst 5 rows:")
print(data.head())

print("\nDataset information:")
print(data.info())

print("\nTemperature statistics:")
print(data["temperature"].describe())

print("\nTotal records:", len(data))

print("\nDataset saved successfully!")
print(output_file)
