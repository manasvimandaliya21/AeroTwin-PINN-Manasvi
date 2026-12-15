
import torch

from models.neural_network import TemperatureNetwork


# Create neural network
model = TemperatureNetwork()

# Generate sample coordinates
coordinates = torch.rand(5, 4)

# Predict temperature
predictions = model(coordinates)

print("AeroTwin - Temperature Prediction")
print("--------------------------------")

print("Input coordinates:")
print(coordinates)

print("\nPredicted temperature:")
print(predictions)

print("\nOutput shape:", predictions.shape)

print("\nNeural network created successfully!")
