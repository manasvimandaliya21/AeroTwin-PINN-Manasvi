
import os
import numpy as np
import pandas as pd
import torch

from backend.models.neural_network import TemperatureNetwork


# 1. Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Running on:", device)


# 2. Load existing trained PINN
model = TemperatureNetwork().to(device)

checkpoint = torch.load(
    "outputs/models/pinn_temperature_model.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Existing PINN loaded successfully!")


# 3. Define virtual sensor positions
sensor_locations = {
    "S001": [0.1, 0.2, 0.3],
    "S002": [0.3, 0.5, 0.4],
    "S003": [0.5, 0.3, 0.6],
    "S004": [0.7, 0.6, 0.5],
    "S005": [0.8, 0.2, 0.7],
    "S006": [0.4, 0.8, 0.9]
}


# 4. Define 10-second observation window
time_values = np.linspace(0, 10, 21)

sensor_records = []

rng = np.random.default_rng(seed=42)


# 5. Generate sensor temperature observations
with torch.no_grad():

    for sensor_id, position in sensor_locations.items():

        for time_value in time_values:

            coordinates = torch.tensor(
                [[
                    position[0],
                    position[1],
                    position[2],
                    time_value / 10.0
                ]],
                dtype=torch.float32
            ).to(device)

            # Predict temperature using existing PINN
            prediction = model(coordinates).item()

            # Convert normalized output to Celsius
            predicted_temperature = (
                prediction * 100.0 + 300.0
            )

            # Add simulated measurement noise
            noise = rng.normal(0, 0.5)

            observed_temperature = (
                predicted_temperature + noise
            )

            sensor_records.append({
                "sensor_id": sensor_id,
                "x": position[0],
                "y": position[1],
                "z": position[2],
                "time": time_value,
                "temperature": observed_temperature
            })


# 6. Create DataFrame
sensor_data = pd.DataFrame(sensor_records)


# 7. Save processed sensor dataset
os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/mock_sensor_data.csv"

sensor_data.to_csv(
    output_path,
    index=False
)


# 8. Display results
print("\nMock sensor data generated successfully!")

print("Total observations:", len(sensor_data))

print("Total sensors:", sensor_data["sensor_id"].nunique())

print("\nTemperature range:")
print(
    sensor_data["temperature"].min(),
    "to",
    sensor_data["temperature"].max()
)

print("\nFirst five observations:")
print(sensor_data.head())

print("\nDataset saved at:", output_path)
