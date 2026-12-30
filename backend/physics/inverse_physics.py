import torch
import torch.nn as nn

from backend.physics.heat_equation import calculate_physics_residual


class LearnableThermalDiffusivity(nn.Module):

    def __init__(self, initial_alpha=0.001):
        super().__init__()

        # Keep the parameter positive during training
        self.log_alpha = nn.Parameter(
            torch.log(torch.tensor(float(initial_alpha)))
        )

    @property
    def alpha(self):
        return torch.exp(self.log_alpha)


def calculate_inverse_physics_loss(
    model,
    coordinates,
    diffusivity_parameter
):

    residual = calculate_physics_residual(
        model,
        coordinates,
        alpha=diffusivity_parameter.alpha
    )

    physics_loss = torch.mean(residual ** 2)

    return physics_loss