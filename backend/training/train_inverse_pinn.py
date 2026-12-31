
import os
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from backend.models.neural_network import TemperatureNetwork
from backend.physics.inverse_physics import (
    LearnableThermalDiffusivity,
    calculate_inverse_physics_loss
)

# Select training device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)

# Load simulated sensor observations
sensor_data = pd.read_csv(
    "data/processed/mock_sensor_data.csv"
)

coordinates = torch.tensor(
    sensor_data[["x", "y", "z", "time"]].values,
    dtype=torch.float32
)

temperatures = torch.tensor(
    sensor_data[["temperature"]].values,
    dtype=torch.float32
)

# Apply the same normalization used by the original PINN
coordinates[:, 3] = coordinates[:, 3] / 10.0
temperatures = (temperatures - 300.0) / 100.0

dataset = TensorDataset(coordinates, temperatures)

train_loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

print("Sensor observations loaded:", len(sensor_data))

# Load the existing trained PINN
model = TemperatureNetwork().to(device)

checkpoint = torch.load(
    "outputs/models/pinn_temperature_model.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])

print("Existing PINN loaded successfully!")

# Create learnable thermal diffusivity
diffusivity_parameter = LearnableThermalDiffusivity(
    initial_alpha=0.001
).to(device)

# Set separate learning rates
optimizer = torch.optim.Adam(
    [
        {"params": model.parameters(), "lr": 0.00001},
        {"params": diffusivity_parameter.parameters(), "lr": 0.00001}
    ]
)

criterion = nn.MSELoss()

epochs = 100
lambda_physics = 0.1

training_history = []

print("\nStarting inverse PINN training...\n")

for epoch in range(epochs):

    model.train()

    total_data_loss = 0.0
    total_physics_loss = 0.0
    total_combined_loss = 0.0
    number_of_batches = 0

    for batch_coordinates, batch_temperatures in train_loader:

        batch_coordinates = batch_coordinates.to(device)
        batch_temperatures = batch_temperatures.to(device)

        # Predict temperature from sensor coordinates
        predictions = model(batch_coordinates)

        # Compare predictions with sensor observations
        data_loss = criterion(
            predictions,
            batch_temperatures
        )

        # Calculate physics loss using learnable diffusivity
        physics_loss = calculate_inverse_physics_loss(
            model,
            batch_coordinates,
            diffusivity_parameter
        )

        # Combine both losses
        combined_loss = (
            data_loss + lambda_physics * physics_loss
        )

        optimizer.zero_grad()
        combined_loss.backward()
        optimizer.step()

        total_data_loss += data_loss.item()
        total_physics_loss += physics_loss.item()
        total_combined_loss += combined_loss.item()

        number_of_batches += 1

    avg_data_loss = total_data_loss / number_of_batches
    avg_physics_loss = total_physics_loss / number_of_batches
    avg_combined_loss = total_combined_loss / number_of_batches

    estimated_alpha = diffusivity_parameter.alpha.item()

    training_history.append({
        "epoch": epoch + 1,
        "data_loss": avg_data_loss,
        "physics_loss": avg_physics_loss,
        "total_loss": avg_combined_loss,
        "estimated_thermal_diffusivity": estimated_alpha
    })

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Data Loss: {avg_data_loss:.6f} "
            f"Physics Loss: {avg_physics_loss:.6f} "
            f"Estimated Alpha: {estimated_alpha:.8f}"
        )

# Save the inverse PINN checkpoint
os.makedirs("outputs/models", exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "estimated_thermal_diffusivity": diffusivity_parameter.alpha.item(),
        "lambda_physics": lambda_physics
    },
    "outputs/models/inverse_pinn_model.pth"
)

# Save training history
os.makedirs("outputs/reports", exist_ok=True)

history_df = pd.DataFrame(training_history)

history_df.to_csv(
    "outputs/reports/inverse_pinn_training_history.csv",
    index=False
)

print("\nInverse PINN training completed!")
print(
    "Estimated thermal diffusivity:",
    diffusivity_parameter.alpha.item()
)
print("Model saved: outputs/models/inverse_pinn_model.pth")
print(
    "Training history saved: "
    "outputs/reports/inverse_pinn_training_history.csv"
)
