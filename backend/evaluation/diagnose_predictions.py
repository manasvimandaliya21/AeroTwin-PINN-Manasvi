
import pandas as pd
import numpy as np


# Load both prediction files
baseline = pd.read_csv(
    "outputs/reports/prediction_results.csv"
)

pinn = pd.read_csv(
    "outputs/reports/pinn_prediction_results.csv"
)


# Calculate absolute errors
baseline_error = np.abs(
    baseline["Actual_Temperature"] -
    baseline["Predicted_Temperature"]
)

pinn_error = np.abs(
    pinn["Actual Temperature"] -
    pinn["Predicted Temperature"]
)


# Display error statistics
print("\nBASELINE ERROR ANALYSIS")
print("-----------------------")
print("Mean error:", baseline_error.mean())
print("Median error:", baseline_error.median())
print("Maximum error:", baseline_error.max())
print("95th percentile:", baseline_error.quantile(0.95))


print("\nPINN ERROR ANALYSIS")
print("-------------------")
print("Mean error:", pinn_error.mean())
print("Median error:", pinn_error.median())
print("Maximum error:", pinn_error.max())
print("95th percentile:", pinn_error.quantile(0.95))


# Compare prediction ranges
print("\nPREDICTION RANGES")
print("-----------------")

print(
    "Baseline:",
    baseline["Predicted_Temperature"].min(),
    "to",
    baseline["Predicted_Temperature"].max()
)

print(
    "PINN:",
    pinn["Predicted Temperature"].min(),
    "to",
    pinn["Predicted Temperature"].max()
)

