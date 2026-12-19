import torch

from backend.models.neural_network import TemperatureNetwork
from backend.physics.heat_equation import calculate_physics_residual
from backend.physics.collocation import generate_collocation_points


# Create the neural network
model = TemperatureNetwork()

# Generate 100 collocation points
coordinates = generate_collocation_points(100)

# Calculate physics residual
residual = calculate_physics_residual(
    model,
    coordinates
)

# Display results
print("Physics residual calculated successfully!")
print("Residual shape:", residual.shape)
print("First 5 residuals:")
print(residual[:5])

# Calculate physics loss
physics_loss = torch.mean(residual ** 2)

print("\nPhysics loss:", physics_loss.item())