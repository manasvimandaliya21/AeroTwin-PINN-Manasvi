
import torch

from backend.physics.heat_equation import calculate_physics_residual


def calculate_physics_loss(model, coordinates):

    residual = calculate_physics_residual(
        model,
        coordinates
    )

    physics_loss = torch.mean(residual ** 2)

    return physics_loss
