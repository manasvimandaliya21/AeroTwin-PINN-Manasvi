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
- Matplotlib
- React
- Three.js
- Plotly

## Project Status

Baseline neural network development and initial Physics-Informed Neural Network (PINN) implementation completed. 
Further physics integration and digital twin development are in progress.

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

Baseline neural network training, evaluation and visualization completed.

Initial Physics-Informed Neural Network implementation, training, evaluation and visualization completed.


## Physics-Informed Neural Network (PINN) Development

### Physics Implementation

The baseline neural network was extended by incorporating the 3D transient heat equation into the training process.

The governing heat equation is:

∂T/∂t = α (∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)

Where:
- T = Temperature
- x, y, z = Spatial coordinates
- t = Time
- α = Thermal diffusivity (0.001)

### Physics-Informed Components

The following components were implemented using PyTorch:

1. Heat equation residual calculation.
2. Automatic differentiation.
3. First-order and second-order derivative calculation.
4. Physics loss calculation.
5. Random collocation point generation.
6. Integration of physics loss into neural network training.

### PINN Training

The combined loss function is:

L_total = L_data + λ L_physics

- Data Loss: Measures the difference between actual and predicted temperatures.
- Physics Loss: Measures violations of the heat equation.
- Physics loss weight (λ): 0.1.
- Optimizer: Adam.
- Training epochs: 100.
- Starting model: Previously trained baseline neural network.

### PINN Evaluation

The trained PINN was evaluated using the test dataset with:

- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)

### PINN Visualizations

1. PINN Actual vs Predicted Temperature.
2. PINN Training Loss Curve showing data loss, physics loss and total loss.

### Baseline vs PINN Comparison

Both models were compared using prediction performance and physics residual measurements.

The physics residual MSE decreased from 0.001222 for the baseline neural network to 0.000817 for the PINN, representing approximately 33.2% reduction.

The PINN achieved lower MAE, while the baseline achieved lower MSE and RMSE and slightly higher R-squared.

### Generated Outputs

- pinn_temperature_model.pth
- pinn_training_loss.csv
- pinn_prediction_results.csv
- pinn_evaluation_results.csv
- pinn_actual_vs_predicted.png
- pinn_training_loss.png
- physics_residual_comparison.csv
- model_performance_comparison.csv


### 3D Frontend Development

- Created a React frontend using Vite.
- Integrated Three.js for 3D visualisation.
- Developed a basic procedural 3D turbine blade mesh.
- Added metallic materials, lighting and a 3D reference grid.
- Implemented interactive rotation and zoom using OrbitControls.
- Created an engineering-style interface for AeroTwin.

**Current Frontend Status:** Basic interactive 3D turbine blade visualisation is working. Integration with PINN temperature predictions is pending.

### DeepXDE Integration

- Installed DeepXDE 1.15.1 with the PyTorch backend.
- Created a separate DeepXDE-based PINN implementation.
- Defined the 3D spatial domain and time domain.
- Implemented the 3D heat equation using DeepXDE.
- Defined the initial temperature condition.
- Trained the DeepXDE model for 2,000 iterations.
- Generated 1,000 temperature predictions.
- Saved the trained model and prediction results.

**Current DeepXDE Status:** Initial-condition-based heat equation PINN prototype successfully trained. Explicit boundary-condition losses and comparison with the existing PyTorch PINN are pending.


### PINN Physics Validation

- Generated 2,000 new unseen collocation points.
- Evaluated the baseline neural network and PINN on the new points.
- Calculated Physics MSE, Mean Absolute Residual and Maximum Absolute Residual.
- Observed approximately 34.1% lower Physics MSE for PINN compared with the baseline.
- Saved the validation results in unseen_physics_validation.csv.

**Validation Outcome:** The PINN demonstrated lower physics residuals than the baseline model on the unseen test points.


### 3D Temperature Heatmap Generation

- Generated a 3D spatial grid containing 8,000 points.
- Loaded the previously trained PyTorch PINN model.
- Predicted temperatures at different spatial coordinates for a fixed time value.
- Created a 3D temperature scatter heatmap using Matplotlib.
- Used colour mapping to represent temperature variations across the 3D domain.
- Saved the generated temperature data in temperature_heatmap_data.csv.
- Saved the visualisation as temperature_heatmap_3d.png.

**Outcome:** Successfully generated a 3D temperature distribution visualisation using PINN predictions. Mapping the temperature distribution onto the turbine blade surface is the next development step.


### 3D PINN Temperature Visualization

- Integrated PINN-generated temperature prediction data with the React and Three.js frontend.
- Created an interactive 3D turbine blade with temperature-based vertex colouring.
- Added a temperature legend displaying five values from the predicted temperature range.
- Connected the visualization to `temperature_heatmap_data.csv`.
- Retained interactive rotation, zoom and pan controls.

**Current Status:** The 3D temperature visualization is implemented as a prototype. CSV-to-blade spatial mapping validation is planned as the next development step.



### Current Development Status


Baseline neural network development, manual PyTorch PINN implementation, training, evaluation and visualisation completed. 
Basic React and Three.js frontend with interactive 3D turbine blade visualisation completed. 
Initial DeepXDE-based PINN implementation and training completed.

Integration of PINN temperature predictions with the 3D turbine blade, further physics validation and temperature heatmap development are in progress. Explicit initial-condition and boundary-condition loss terms in the original PyTorch PINN are not yet fully implemented.





