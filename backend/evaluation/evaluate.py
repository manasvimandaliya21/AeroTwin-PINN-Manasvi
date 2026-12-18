
import torch
import pandas as pd
import numpy as np

from pathlib import Path
import sys


# Find project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Import neural network
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from models.neural_network import TemperatureNetwork


# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load test dataset
test_file = PROJECT_ROOT / "data" / "processed" / "test_data.csv"

test_data = pd.read_csv(test_file)

X_test = test_data[["x", "y", "z", "time"]].copy()
actual = test_data["temperature"].values


# Apply same scaling used during training
X_test["time"] = X_test["time"] / 10.0

X_test = torch.tensor(
    X_test.values,
    dtype=torch.float32
).to(device)


# Load trained model
model = TemperatureNetwork().to(device)

model_file = PROJECT_ROOT / "outputs" / "models" / "temperature_model.pth"

checkpoint = torch.load(
    model_file,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()


# Generate predictions
with torch.no_grad():
    predictions = model(X_test).cpu().numpy().flatten()


# Convert scaled predictions back to original temperature
predictions = predictions * 100.0 + 300.0


# Calculate evaluation metrics
errors = actual - predictions

mse = np.mean(errors ** 2)
mae = np.mean(np.abs(errors))
rmse = np.sqrt(mse)

ss_res = np.sum(errors ** 2)
ss_tot = np.sum((actual - np.mean(actual)) ** 2)

r2 = 1 - (ss_res / ss_tot)


# Display results
print("\nAeroTwin Model Evaluation")
print("-------------------------")

print(f"MSE  : {mse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R2   : {r2:.6f}")


# Save evaluation report
report_folder = PROJECT_ROOT / "outputs" / "reports"

report_folder.mkdir(parents=True, exist_ok=True)

report = pd.DataFrame({
    "Metric": ["MSE", "MAE", "RMSE", "R2"],
    "Value": [mse, mae, rmse, r2]
})

report.to_csv(
    report_folder / "evaluation_results.csv",
    index=False
)


# Save actual and predicted temperatures
comparison = pd.DataFrame({
    "Actual_Temperature": actual,
    "Predicted_Temperature": predictions
})

comparison.to_csv(
    report_folder / "prediction_results.csv",
    index=False
)


print("\nEvaluation completed successfully!")
print("Reports saved in:", report_folder)
