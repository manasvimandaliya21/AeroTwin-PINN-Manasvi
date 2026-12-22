
import deepxde as dde
import numpy as np

# Use PyTorch backend
dde.backend.set_default_backend("pytorch")

# Thermal diffusivity
alpha = 0.001

# Define the 3D space and time domain
space = dde.geometry.Cuboid([0, 0, 0], [1, 1, 1])
time = dde.geometry.TimeDomain(0, 10)
geomtime = dde.geometry.GeometryXTime(space, time)

# Define the 3D heat equation
def heat_equation(inputs, temperature):
    temperature_t = dde.grad.jacobian(
        temperature, inputs, i=0, j=3
    )

    temperature_xx = dde.grad.hessian(
        temperature, inputs, component=0, i=0, j=0
    )

    temperature_yy = dde.grad.hessian(
        temperature, inputs, component=0, i=1, j=1
    )

    temperature_zz = dde.grad.hessian(
        temperature, inputs, component=0, i=2, j=2
    )

    return temperature_t - alpha * (
        temperature_xx + temperature_yy + temperature_zz
    )

# Define initial temperature
def initial_temperature(x):
    return (
        300
        + 100
        * np.sin(np.pi * x[:, 0:1])
        * np.sin(np.pi * x[:, 1:2])
        * np.sin(np.pi * x[:, 2:3])
    )

initial_condition = dde.icbc.IC(
    geomtime,
    initial_temperature,
    lambda x, on_initial: on_initial,
)

# Define the PINN model
data = dde.data.TimePDE(
    geomtime,
    heat_equation,
    [initial_condition],
    num_domain=2000,
    num_boundary=100,
    num_initial=500,
)

network = dde.nn.FNN(
    [4, 32, 32, 32, 1],
    "tanh",
    "Glorot normal",
)

model = dde.Model(data, network)

# Train the model
model.compile("adam", lr=0.001)
loss_history, train_state = model.train(iterations=2000)

# Save predictions
test_points = geomtime.random_points(1000)
predictions = model.predict(test_points)

np.savetxt(
    "deepxde_predictions.csv",
    np.column_stack((test_points, predictions)),
    delimiter=",",
    header="x,y,z,time,temperature",
    comments="",
)

# Save trained model
model.save("deepxde_heat_model")

print("DeepXDE PINN training completed!")
print("Predictions saved to deepxde_predictions.csv")
