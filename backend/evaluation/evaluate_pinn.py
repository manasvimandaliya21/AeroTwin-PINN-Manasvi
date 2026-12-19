
import os
import pandas as pd
import torch
import numpy as np

from backend.models.neural_network import TemperatureNetwork


# 1. Load test dataset
test_data = pd.read_csv("data/processed/test_data.csv")

coordinates = torch.tensor(
    test_data[["x", "y", "z", "time"]].values,
    dtype=torch.float32
)

actual_temperature = test_data["temperature"].values

# Apply the same input scaling used during training
coordinates[:, 3] = coordinates[:, 3] / 10.0


# 2. Load trained PINN model
model = TemperatureNetwork()

checkpoint = torch.load(
    "outputs/models/pinn_temperature_model.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()


# 3. Generate predictions
with torch.no_grad():
    predicted_scaled = model(coordinates)

predicted_temperature = (
    predicted_scaled.numpy().flatten() * 100.0 + 300.0
)


# 4. Calculate evaluation metrics
mse = np.mean(
    (actual_temperature - predicted_temperature) ** 2
)

mae = np.mean(
    np.abs(actual_temperature - predicted_temperature)
)

rmse = np.sqrt(mse)

ss_total = np.sum(
    (actual_temperature - np.mean(actual_temperature)) ** 2
)

ss_residual = np.sum(
    (actual_temperature - predicted_temperature) ** 2
)

r2 = 1 - (ss_residual / ss_total)


# 5. Display results
print("\nPINN Evaluation Results")
print("-----------------------")
print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# 6. Save prediction results
os.makedirs("outputs/reports", exist_ok=True)

prediction_results = pd.DataFrame({
    "Actual Temperature": actual_temperature,
    "Predicted Temperature": predicted_temperature
})

prediction_results.to_csv(
    "outputs/reports/pinn_prediction_results.csv",
    index=False
)


# 7. Save evaluation metrics
evaluation_results = pd.DataFrame({
    "Metric": ["MSE", "MAE", "RMSE", "R2 Score"],
    "Value": [mse, mae, rmse, r2]
})

evaluation_results.to_csv(
    "outputs/reports/pinn_evaluation_results.csv",
    index=False
)

print("\nPINN evaluation completed successfully!")
print("Prediction results saved!")
print("Evaluation metrics saved!")
