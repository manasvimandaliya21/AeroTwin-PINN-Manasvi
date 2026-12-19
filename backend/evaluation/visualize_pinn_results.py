
import pandas as pd
import matplotlib.pyplot as plt


# 1. Load PINN prediction results
predictions = pd.read_csv(
    "outputs/reports/pinn_prediction_results.csv"
)

# 2. Load PINN training history
loss_data = pd.read_csv(
    "outputs/reports/pinn_training_loss.csv"
)


# 3. Actual vs Predicted Temperature
plt.figure(figsize=(8, 5))

plt.scatter(
    predictions["Actual Temperature"],
    predictions["Predicted Temperature"],
    color="teal",
    alpha=0.6
)

plt.plot(
    [300, 400],
    [300, 400],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.title("PINN: Actual vs Predicted Temperature")
plt.grid(True)

plt.savefig(
    "outputs/plots/pinn_actual_vs_predicted.png"
)




# 4. PINN Training Loss
plt.figure(figsize=(8, 5))

plt.plot(
    loss_data["epoch"],
    loss_data["data_loss"],
    label="Data Loss",
    color="blue"
)

plt.plot(
    loss_data["epoch"],
    loss_data["physics_loss"],
    label="Physics Loss",
    color="green"
)

plt.plot(
    loss_data["epoch"],
    loss_data["total_loss"],
    label="Total Loss",
    color="orange"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PINN Training Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    "outputs/plots/pinn_training_loss.png"
)

#Display Plots
plt.show()


print("PINN visualizations created successfully!")
