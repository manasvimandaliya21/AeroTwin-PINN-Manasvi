
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
import sys


# Find project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Import existing neural network
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from models.neural_network import TemperatureNetwork


# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("AeroTwin - Neural Network Training")
print("-----------------------------------")
print("Device:", device)


# Load training and testing datasets
train_file = PROJECT_ROOT / "data" / "processed" / "train_data.csv"
test_file = PROJECT_ROOT / "data" / "processed" / "test_data.csv"

train_data = pd.read_csv(train_file)
test_data = pd.read_csv(test_file)


# Separate input coordinates and temperature
X_train = train_data[["x", "y", "z", "time"]].copy()
y_train = train_data[["temperature"]].copy()

X_test = test_data[["x", "y", "z", "time"]].copy()
y_test = test_data[["temperature"]].copy()


# Scale time from 0-10 to 0-1
X_train["time"] = X_train["time"] / 10.0
X_test["time"] = X_test["time"] / 10.0


# Scale temperature from approximately 300-400 to 0-1
y_train = (y_train - 300.0) / 100.0
y_test = (y_test - 300.0) / 100.0


# Convert data into PyTorch tensors
X_train = torch.tensor(
    X_train.values, dtype=torch.float32
)

y_train = torch.tensor(
    y_train.values, dtype=torch.float32
)

X_test = torch.tensor(
    X_test.values, dtype=torch.float32
)

y_test = torch.tensor(
    y_test.values, dtype=torch.float32
)


# Create training DataLoader
train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)


# Create neural network
model = TemperatureNetwork().to(device)


# Define loss function and optimizer
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Training settings
epochs = 500

print("\nStarting model training...\n")

# Store training loss for every epoch
training_losses = []

# Training loop
for epoch in range(epochs):

    model.train()

    total_loss = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Make predictions
        predictions = model(inputs)

        # Calculate loss
        loss = criterion(predictions, targets)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    training_losses.append(average_loss)

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {average_loss:.6f}"
        )


# Evaluate test dataset
model.eval()

with torch.no_grad():

    X_test = X_test.to(device)
    y_test = y_test.to(device)

    predictions = model(X_test)

    test_loss = criterion(predictions, y_test)


print("\nTraining completed successfully!")

print("Final test MSE (scaled):", test_loss.item())


# Save trained model
output_folder = PROJECT_ROOT / "outputs" / "models"
output_folder.mkdir(parents=True, exist_ok=True)

model_path = output_folder / "temperature_model.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_time_scale": 10.0,
        "temperature_min": 300.0,
        "temperature_scale": 100.0
    },
    model_path
)

# Save training loss history
loss_folder = PROJECT_ROOT / "outputs" / "reports"
loss_folder.mkdir(parents=True, exist_ok=True)

loss_data = pd.DataFrame({
    "Epoch": range(1, epochs + 1),
    "Training_Loss": training_losses
})

loss_data.to_csv(
    loss_folder / "training_loss.csv",
    index=False
)

print("Training loss history saved successfully!")
print("\nTrained model saved successfully!")
print("Model location:", model_path)

