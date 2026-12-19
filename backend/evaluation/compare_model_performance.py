
import pandas as pd


# Load baseline evaluation results
baseline = pd.read_csv(
    "outputs/reports/evaluation_results.csv"
)

# Load PINN evaluation results
pinn = pd.read_csv(
    "outputs/reports/pinn_evaluation_results.csv"
)


# Create comparison table
comparison = pd.DataFrame({
    "Metric": baseline["Metric"],
    "Baseline NN": baseline["Value"],
    "PINN": pinn["Value"]
})


# Display comparison
print("\nBaseline vs PINN Performance")
print("-----------------------------")
print(comparison.to_string(index=False))


# Save comparison
comparison.to_csv(
    "outputs/reports/model_performance_comparison.csv",
    index=False
)

print("\nModel performance comparison saved successfully!")
