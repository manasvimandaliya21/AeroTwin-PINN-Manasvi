
import pandas as pd
import torch

from backend.models.neural_network import TemperatureNetwork
from backend.physics.collocation import generate_collocation_points
from backend.physics.heat_equation import calculate_physics_residual


# 1. Generate new unseen points
torch.manual_seed(123)

unseen_coordinates = generate_collocation_points(2000)


# 2. Evaluate physics residual
def validate_model(model_path, model_name):

    model = TemperatureNetwork()

    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    residual = calculate_physics_residual(
        model,
        unseen_coordinates
    )

    physics_mse = torch.mean(residual ** 2).item()

    mean_residual = torch.mean(
        torch.abs(residual)
    ).item()

    maximum_residual = torch.max(
        torch.abs(residual)
    ).item()

    return {
        "Model": model_name,
        "Unseen Physics MSE": physics_mse,
        "Mean Absolute Residual": mean_residual,
        "Maximum Absolute Residual": maximum_residual
    }


# 3. Validate both models
baseline = validate_model(
    "outputs/models/temperature_model.pth",
    "Baseline Neural Network"
)

pinn = validate_model(
    "outputs/models/pinn_temperature_model.pth",
    "Physics-Informed Neural Network"
)


# 4. Display results
results = pd.DataFrame([baseline, pinn])

print("\nUnseen-Point Physics Validation")
print(results.to_string(index=False))


# 5. Save results
results.to_csv(
    "outputs/reports/unseen_physics_validation.csv",
    index=False
)

print("\nUnseen-point validation saved successfully!")
