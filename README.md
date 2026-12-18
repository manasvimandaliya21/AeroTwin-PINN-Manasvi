# AeroTwin-PINN-Manasvi
Physics-Informed Neural Network for turbine blade temperature prediction.

# AeroTwin – Physics-Informed Neural Networks

## Project Overview

AeroTwin is a Scientific Machine Learning project that
uses Physics-Informed Neural Networks (PINNs) to predict
temperature distribution in an aerospace turbine blade.

## Problem Statement

Traditional deep learning models depend heavily on
large datasets. AeroTwin aims to combine available
temperature data with physical equations to improve
temperature predictions.

## Objectives

1. Develop a temperature prediction neural network.
2. Implement the heat equation.
3. Build a physics-based loss function.
4. Train a Physics-Informed Neural Network.
5. Generate temperature distribution visualisations.
6. Develop a digital twin dashboard.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- DeepXDE
- Matplotlib
- React
- Three.js
- Plotly

## Project Status

Initial development and mathematical modelling.

## Developer

Manasvi Mandaliya


## Baseline Neural Network Development

A PyTorch-based neural network was developed to predict turbine blade temperature using spatial coordinates and time.

### Model Architecture
- Input features: X, Y, Z and Time
- Three hidden layers
- 32 neurons per hidden layer
- Tanh activation function
- One output neuron for temperature prediction

### Model Training
- Framework: PyTorch
- Optimizer: Adam
- Loss function: Mean Squared Error
- Training epochs: 500
- Batch size: 128
- Learning rate: 0.001

### Model Evaluation
The trained model was evaluated using:
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)

### Visualizations
1. Actual vs Predicted Temperature
2. Neural Network Training Loss Curve

### Generated Outputs
- temperature_model.pth
- evaluation_results.csv
- prediction_results.csv
- training_loss.csv
- actual_vs_predicted.png
- training_loss.png

### Current Development Status

Baseline neural network training, evaluation and
visualization completed.

Physics-informed loss implementation is the next
development stage.
