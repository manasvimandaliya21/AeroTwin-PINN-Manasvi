
import torch

# Thermal diffusivity from our dataset
ALPHA = 0.001

# Time was divided by 10 during neural network training
TIME_SCALE = 10.0


def calculate_physics_residual(model, coordinates, alpha=ALPHA):

    # Enable automatic differentiation
    coordinates = coordinates.clone().detach().requires_grad_(True)

    # Get normalized temperature prediction
    temperature = model(coordinates)

    # Calculate first-order derivatives
    derivatives = torch.autograd.grad(
        temperature,
        coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True
    )[0]

    # First-order derivatives
    dT_dx = derivatives[:, 0:1]
    dT_dy = derivatives[:, 1:2]
    dT_dz = derivatives[:, 2:3]
    dT_dt = derivatives[:, 3:4]

    # Calculate second-order spatial derivatives
    d2T_dx2 = torch.autograd.grad(
        dT_dx,
        coordinates,
        grad_outputs=torch.ones_like(dT_dx),
        create_graph=True
    )[0][:, 0:1]

    d2T_dy2 = torch.autograd.grad(
        dT_dy,
        coordinates,
        grad_outputs=torch.ones_like(dT_dy),
        create_graph=True
    )[0][:, 1:2]

    d2T_dz2 = torch.autograd.grad(
        dT_dz,
        coordinates,
        grad_outputs=torch.ones_like(dT_dz),
        create_graph=True
    )[0][:, 2:3]

    # Calculate the 3D heat equation residual
    spatial_derivatives = d2T_dx2 + d2T_dy2 + d2T_dz2

    residual = dT_dt - (alpha * TIME_SCALE * spatial_derivatives)

    return residual
