
import os
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from backend.models.neural_network import TemperatureNetwork
from backend.physics.physics_loss import calculate_physics_loss
from backend.physics.collocation import generate_collocation_points


# 1. Set up device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)


# 2. Load training dataset
train_data = pd.read_csv("data/processed/train_data.csv")

coordinates = torch.tensor(
    train_data[["x", "y", "z", "time"]].values,
    dtype=torch.float32
)

temperatures = torch.tensor(
    train_data[["temperature"]].values,
    dtype=torch.float32
)

# Apply the same scaling used in baseline training
coordinates[:, 3] = coordinates[:, 3] / 10.0
temperatures = (temperatures - 300.0) / 100.0


# 3. Prepare training batches
dataset = TensorDataset(coordinates, temperatures)

train_loader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=True
)


# 4. Create model and load baseline weights
model = TemperatureNetwork().to(device)

checkpoint = torch.load(
    "outputs/models/temperature_model.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])

print("Baseline model loaded successfully!")


# 5. Set up training
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

criterion = nn.MSELoss()

epochs = 100
lambda_physics = 0.1

training_history = []


# 6. PINN training loop
for epoch in range(epochs):

    model.train()

    total_data_loss = 0.0
    total_physics_loss = 0.0
    total_combined_loss = 0.0
    number_of_batches = 0

    for batch_coordinates, batch_temperatures in train_loader:

        batch_coordinates = batch_coordinates.to(device)
        batch_temperatures = batch_temperatures.to(device)

        # Predict temperature using neural network
        predictions = model(batch_coordinates)

        # Calculate data loss
        data_loss = criterion(
            predictions,
            batch_temperatures
        )

        # Generate collocation points
        collocation_points = generate_collocation_points(
            len(batch_coordinates)
        ).to(device)

        # Calculate physics loss
        physics_loss = calculate_physics_loss(
            model,
            collocation_points
        )

        # Combine both losses
        combined_loss = (
            data_loss + lambda_physics * physics_loss
        )

        # Update model parameters
        optimizer.zero_grad()

        combined_loss.backward()

        optimizer.step()

        total_data_loss += data_loss.item()
        total_physics_loss += physics_loss.item()
        total_combined_loss += combined_loss.item()

        number_of_batches += 1

    # Calculate average losses for this epoch
    avg_data_loss = total_data_loss / number_of_batches
    avg_physics_loss = total_physics_loss / number_of_batches
    avg_combined_loss = total_combined_loss / number_of_batches

    training_history.append({
        "epoch": epoch + 1,
        "data_loss": avg_data_loss,
        "physics_loss": avg_physics_loss,
        "total_loss": avg_combined_loss
    })

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Data Loss: {avg_data_loss:.6f} "
            f"Physics Loss: {avg_physics_loss:.6f} "
            f"Total Loss: {avg_combined_loss:.6f}"
        )


# 7. Save trained PINN model
os.makedirs("outputs/models", exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_time_scale": 10,
        "temperature_min": 300,
        "temperature_scale": 100,
        "lambda_physics": lambda_physics
    },
    "outputs/models/pinn_temperature_model.pth"
)


# 8. Save training history
os.makedirs("outputs/reports", exist_ok=True)

history_df = pd.DataFrame(training_history)

history_df.to_csv(
    "outputs/reports/pinn_training_loss.csv",
    index=False
)


print("\nPINN training completed successfully!")
print("PINN model saved successfully!")
print("Training history saved successfully!")
