
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# Find project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# File locations
report_folder = PROJECT_ROOT / "outputs" / "reports"
plot_folder = PROJECT_ROOT / "outputs" / "plots"

plot_folder.mkdir(parents=True, exist_ok=True)


# Load prediction results
prediction_data = pd.read_csv(
    report_folder / "prediction_results.csv"
)

actual = prediction_data["Actual_Temperature"]
predicted = prediction_data["Predicted_Temperature"]


# Graph 1: Actual vs Predicted Temperature
plt.figure(figsize=(8, 5))

plt.scatter(
    actual,
    predicted,
    color="deepskyblue",
    alpha=0.7,
    label="Predictions"
)

minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red",
    label="Perfect Prediction"
)

plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.title("Actual vs Predicted Temperature")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    plot_folder / "actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)




# Graph 2: Training Loss Curve
loss_data = pd.read_csv(
    report_folder / "training_loss.csv"
)

plt.figure(figsize=(8, 5))

plt.plot(
    loss_data["Epoch"],
    loss_data["Training_Loss"],
    color="orange",
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Scaled MSE Loss")
plt.title("Neural Network Training Loss")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    plot_folder / "training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

# Display both graphs
plt.show()


print("\nBoth graphs created successfully!")
print("Graph location:", plot_folder)
