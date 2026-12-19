
import pandas as pd
import torch

from backend.models.neural_network import TemperatureNetwork
from backend.physics.collocation import generate_collocation_points
from backend.physics.heat_equation import calculate_physics_residual


# 1. Generate common collocation points
torch.manual_seed(42)

coordinates = generate_collocation_points(2000)


# 2. Function to evaluate physics residual
def evaluate_model(model_path, model_name):

    model = TemperatureNetwork()

    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Keep gradients enabled for automatic differentiation
    residual = calculate_physics_residual(
        model,
        coordinates
    )

    physics_mse = torch.mean(residual ** 2).item()
    mean_absolute_residual = torch.mean(
        torch.abs(residual)
    ).item()

    maximum_residual = torch.max(
        torch.abs(residual)
    ).item()

    return {
        "Model": model_name,
        "Physics MSE": physics_mse,
        "Mean Absolute Residual": mean_absolute_residual,
        "Maximum Absolute Residual": maximum_residual
    }


# 3. Evaluate baseline and PINN
baseline_results = evaluate_model(
    "outputs/models/temperature_model.pth",
    "Baseline Neural Network"
)

pinn_results = evaluate_model(
    "outputs/models/pinn_temperature_model.pth",
    "Physics-Informed Neural Network"
)


# 4. Display comparison
results = pd.DataFrame([
    baseline_results,
    pinn_results
])

print("\nPhysics Residual Comparison")
print(results.to_string(index=False))


# 5. Save comparison
results.to_csv(
    "outputs/reports/physics_residual_comparison.csv",
    index=False
)

print("\nPhysics residual comparison saved successfully!")
