
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backend.models.neural_network import TemperatureNetwork


# 1. Load the trained PINN model
model = TemperatureNetwork()

checkpoint = torch.load(
    "outputs/models/pinn_temperature_model.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# 2. Generate 3D spatial grid
x = np.linspace(0, 1, 20)
y = np.linspace(0, 1, 20)
z = np.linspace(0, 1, 20)

X, Y, Z = np.meshgrid(x, y, z)

# Select a fixed time
time = 0.5

coordinates = np.column_stack((
    X.flatten(),
    Y.flatten(),
    Z.flatten(),
    np.full(X.size, time)
))

# Convert coordinates to PyTorch tensor
input_data = torch.tensor(
    coordinates,
    dtype=torch.float32
)


# 3. Generate temperature predictions
with torch.no_grad():
    predicted_scaled = model(input_data)

predicted_temperature = (
    predicted_scaled.numpy().flatten() * 100 + 300
)


# 4. Save heatmap data
os.makedirs("outputs/reports", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

heatmap_data = pd.DataFrame({
    "x": coordinates[:, 0],
    "y": coordinates[:, 1],
    "z": coordinates[:, 2],
    "time": coordinates[:, 3],
    "Predicted Temperature": predicted_temperature
})

heatmap_data.to_csv(
    "outputs/reports/temperature_heatmap_data.csv",
    index=False
)


# 5. Create 3D temperature heatmap
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    coordinates[:, 0],
    coordinates[:, 1],
    coordinates[:, 2],
    c=predicted_temperature,
    cmap="coolwarm",
    s=12
)

fig.colorbar(
    scatter,
    ax=ax,
    label="Temperature"
)

ax.set_title("AeroTwin - 3D Temperature Heatmap")
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_zlabel("Z Position")

plt.tight_layout()

plt.savefig(
    "outputs/plots/temperature_heatmap_3d.png",
    dpi=300
)

plt.show()

print("3D Temperature Heatmap generated successfully!")
print("Temperature data saved!")
print("Heatmap image saved!")
