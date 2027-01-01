
import os
import pandas as pd
import numpy as np
import torch

from backend.models.neural_network import TemperatureNetwork
from backend.physics.heat_equation import calculate_physics_residual


# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Validation device:", device)


# Load unseen test data
test_data = pd.read_csv("data/processed/test_data.csv")

coordinates = torch.tensor(
    test_data[["x", "y", "z", "time"]].values,
    dtype=torch.float32
).to(device)

coordinates[:, 3] = coordinates[:, 3] / 10.0

actual_temperatures = test_data["temperature"].values


# Load original PINN
original_model = TemperatureNetwork().to(device)

original_checkpoint = torch.load(
    "outputs/models/pinn_temperature_model.pth",
    map_location=device
)

original_model.load_state_dict(
    original_checkpoint["model_state_dict"]
)


# Load inverse PINN
inverse_model = TemperatureNetwork().to(device)

inverse_checkpoint = torch.load(
    "outputs/models/inverse_pinn_model.pth",
    map_location=device
)

inverse_model.load_state_dict(
    inverse_checkpoint["model_state_dict"]
)

estimated_alpha = inverse_checkpoint[
    "estimated_thermal_diffusivity"
]


# Generate predictions
original_model.eval()
inverse_model.eval()

with torch.no_grad():

    original_predictions = (
        original_model(coordinates).cpu().numpy().flatten()
        * 100.0 + 300.0
    )

    inverse_predictions = (
        inverse_model(coordinates).cpu().numpy().flatten()
        * 100.0 + 300.0
    )


# Calculate evaluation metrics
def calculate_metrics(actual, predicted):

    mse = np.mean((actual - predicted) ** 2)
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(mse)

    ss_total = np.sum((actual - np.mean(actual)) ** 2)
    ss_error = np.sum((actual - predicted) ** 2)

    r2 = 1 - (ss_error / ss_total)

    return mse, mae, rmse, r2


original_metrics = calculate_metrics(
    actual_temperatures,
    original_predictions
)

inverse_metrics = calculate_metrics(
    actual_temperatures,
    inverse_predictions
)


# Calculate physics residuals
original_residual = calculate_physics_residual(
    original_model,
    coordinates,
    alpha=0.001
)

inverse_residual = calculate_physics_residual(
    inverse_model,
    coordinates,
    alpha=estimated_alpha
)

original_residual_mse = torch.mean(
    original_residual ** 2
).item()

inverse_residual_mse = torch.mean(
    inverse_residual ** 2
).item()


# Prepare comparison report
results = pd.DataFrame({
    "Model": ["Original PINN", "Inverse PINN"],
    "MSE": [original_metrics[0], inverse_metrics[0]],
    "MAE": [original_metrics[1], inverse_metrics[1]],
    "RMSE": [original_metrics[2], inverse_metrics[2]],
    "R2": [original_metrics[3], inverse_metrics[3]],
    "Physics_Residual_MSE": [
        original_residual_mse,
        inverse_residual_mse
    ]
})


# Save validation results
os.makedirs("outputs/reports", exist_ok=True)

results.to_csv(
    "outputs/reports/inverse_pinn_validation_results.csv",
    index=False
)

predictions_report = pd.DataFrame({
    "Actual_Temperature": actual_temperatures,
    "Original_PINN_Prediction": original_predictions,
    "Inverse_PINN_Prediction": inverse_predictions
})

predictions_report.to_csv(
    "outputs/reports/inverse_pinn_test_predictions.csv",
    index=False
)


# Display results
print("\nEstimated thermal diffusivity:", estimated_alpha)

print("\nOriginal PINN vs Inverse PINN Validation:")
print(results.to_string(index=False))

print("\nValidation completed successfully!")
print("Validation metrics saved.")
print("Test predictions saved.")
