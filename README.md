# AeroTwin-PINN-Manasvi
Physics-Informed Neural Network for turbine blade temperature prediction.

**Individual Internship Project | Infotact Solutions**

AeroTwin is a Scientific Machine Learning project that uses Physics-Informed Neural Networks (PINNs) to predict temperature distribution using spatial coordinates and time, with an interactive 3D turbine blade visualization.

## Project Overview

Traditional deep learning models rely heavily on training data. AeroTwin explores combining data-driven neural network predictions with physical equations to improve physics consistency in temperature prediction.

## Project Objectives

1. Develop a temperature prediction neural network.
2. Implement the heat equation.
3. Build a physics-based loss function.
4. Train and evaluate a Physics-Informed Neural Network.
5. Validate model physics residuals on unseen points.
6. Generate 3D temperature distribution data.
7. Develop an interactive 3D visualization dashboard.

## Technologies Used

- Python
- PyTorch
- DeepXDE
- NumPy
- Pandas
- Matplotlib
- React
- JavaScript
- Three.js
- CSS

---

# Week 1 – Dataset Preparation and PINN Development

## 1. Dataset Generation and Preprocessing

- Generated a synthetic temperature dataset containing 2,500 records.
- Used X, Y, Z and time as input features.
- Used temperature as the prediction target.
- Prepared 2,000 training records and 500 testing records.
- Applied the required preprocessing and scaling.

## 2. Baseline Neural Network

Developed a PyTorch-based neural network for temperature prediction.

**Model Architecture**
- Four input features: X, Y, Z and Time.
- Three hidden layers.
- 32 neurons per hidden layer.
- Tanh activation function.
- One output neuron for temperature prediction.

**Training Configuration**
- Optimizer: Adam ((Adaptive Moment Estimation))
- Loss function: Mean Squared Error(MSE)
- Training epochs: 500.
- Batch size: 128.
- Learning rate: 0.001.

## 3. Physics-Informed Neural Network

Extended the baseline neural network by incorporating the 3D transient heat equation:

\[
\frac{\partial T}{\partial t}
=
\alpha\left(
\frac{\partial^2T}{\partial x^2}
+
\frac{\partial^2T}{\partial y^2}
+
\frac{\partial^2T}{\partial z^2}
\right)
\]

Where:
- T = Temperature
- x, y, z = Spatial coordinates
- t = Time
- α = Thermal diffusivity (0.001)

**Implemented Components**
- Heat equation residual calculation.
- Automatic differentiation.
- First-order and second-order derivatives.
- Physics loss calculation.
- Random collocation point generation.
- Combined data and physics loss.

The combined loss function is:

\[
L_{\text{total}}=L_{\text{data}}+\lambda L_{\text{physics}}
\]

The physics loss weight used was 0.1.

## 4. Model Evaluation

Evaluated the baseline and PINN models using:
- Mean Squared Error (MSE).
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R-squared (R²).
- Physics residual MSE.

### Baseline vs PINN Physics Comparison

| Metric | Baseline | PINN |
|---|---:|---:|
| Physics Residual MSE | 0.001222 | 0.000817 |

The PINN achieved approximately **33.2% lower physics residual MSE** than the baseline.

The PINN also achieved lower MAE, while the baseline performed better on MSE, RMSE and slightly on R².

## 5. Generated Outputs

- Trained model checkpoint.
- Training loss records.
- Prediction results.
- Evaluation results.
- Actual vs predicted temperature plot.
- Training loss visualization.
- Physics residual comparison.
- Model performance comparison.

**Week 1 Outcome:** Completed dataset preparation, preprocessing, baseline neural network development, physics-informed model implementation, training and initial evaluation.

---

# Week 2 – Validation and 3D Visualization

## 1. DeepXDE Integration

- Installed DeepXDE 1.15.1 with the PyTorch backend.
- Created a separate DeepXDE-based PINN implementation.
- Defined the spatial and time domains.
- Implemented the 3D heat equation.
- Defined the initial temperature condition.
- Trained the model for 2,000 iterations.
- Generated 1,000 temperature predictions.

**Outcome:** Developed and trained an initial DeepXDE heat-equation PINN prototype.

## 2. Unseen-Point Physics Validation

- Generated 2,000 new unseen collocation points.
- Used random seed 123.
- Evaluated baseline and PINN physics residuals.
- Compared Physics MSE, Mean Absolute Residual and Maximum Absolute Residual.

### Validation Results

| Metric | Baseline | PINN |
|---|---:|---:|
| Physics Residual MSE | 0.001343 | 0.000885 |
| Mean Absolute Residual | 0.028731 | 0.023158 |
| Maximum Absolute Residual | 0.128433 | 0.117003 |

The PINN achieved approximately **34.1% lower physics residual MSE** on the evaluated unseen points.

**Outcome:** The PINN demonstrated improved physics consistency on the sampled unseen points.

## 3. 3D Temperature Heatmap Generation

- Generated a 20 × 20 × 20 spatial grid containing 8,000 points.
- Loaded the trained PyTorch PINN model.
- Generated temperature predictions at fixed normalized time 0.5.
- Exported coordinates and predictions to CSV.
- Generated a 3D temperature heatmap using Matplotlib.

Generated files:
- `temperature_heatmap_data.csv`
- `temperature_heatmap_3d.png`

## 4. React and Three.js Integration

- Created a React frontend using Vite.
- Integrated Three.js for 3D visualization.
- Developed a procedural 3D turbine blade.
- Added metallic materials, lighting and a reference grid.
- Integrated PINN-generated temperature prediction data.
- Applied temperature-based vertex colouring.
- Added a temperature legend displaying five values.
- Implemented interactive rotation, zoom and pan controls.

## 5. CSV and Mapping Validation

The frontend CSV was checked for completeness.

| Validation Check | Result |
|---|---:|
| Total records | 8,000 |
| Unique X coordinates | 20 |
| Unique Y coordinates | 20 |
| Unique Z coordinates | 20 |
| Fixed time value | 0.5 |
| Missing values | 0 |
| Minimum temperature | 290.19388 |
| Maximum temperature | 388.02118 |

The frontend CSV index calculation was corrected to match NumPy's default meshgrid flattening order.

The blade vertex mapping was updated to use the generated geometry's bounding box and normalized coordinates.

## 6. Frontend Testing

| Test | Result |
|---|---|
| 3D blade rendering | Passed |
| Temperature-based colouring | Passed visually |
| Five-value legend | Passed |
| Mouse rotation | Passed |
| Scroll zoom | Passed |

**Week 2 Outcome:** Completed unseen-point physics evaluation, DeepXDE implementation exploration, heatmap generation, frontend integration, CSV completeness checks and interactive visualization testing.

---

# Project Limitations and Future Improvements

- The turbine blade is procedurally generated and is not calibrated to real turbine geometry.
- The normalized mapping is a visualization approach and does not establish physical temperature accuracy at real turbine locations.
- Explicit initial and boundary condition loss terms have not yet been fully implemented in the original PyTorch PINN.
- Further improvements can include physical geometry calibration, more rigorous spatial validation and additional physics-based constraints.
- The 3D dashboard can be extended with additional analytical features.

# Project Documentation

Detailed internship progress reports:

- [Week 1 Progress Report](reports/WEEK_1_PROGRESS.md)
- [Week 2 Progress Report](reports/WEEK_2_PROGRESS.md)
- [Week 2 Technical Validation Report](reports/WEEK_2_VALIDATION_REPORT.md)

# Current Project Status

**Week 1 and Week 2 development milestones completed.**

The project currently includes:
- Synthetic dataset and preprocessing pipeline.
- Baseline PyTorch temperature prediction model.
- Physics-Informed Neural Network.
- DeepXDE PINN prototype.
- Model evaluation and unseen-point physics validation.
- 3D temperature heatmap generation.
- Interactive React and Three.js turbine blade visualization.
- CSV completeness and frontend functional testing.

Further physical validation and model improvements are planned for subsequent development stages.


## Week 3 – Inverse Problem Solving

## 1. Mock Sensor Data Generation

As part of Week 3, a simulated sensor dataset was generated using the existing trained (PINN).

Six virtual sensors were positioned at different spatial coordinates on the turbine blade.

The dataset contains:
- 6 virtual temperature sensors
- 126 temperature observations
- 21 observations per sensor
- Simulation time ranging from 0 to 10 seconds
- Simulated measurement noise added to observations

The generated sensor readings were saved in:

`data/processed/mock_sensor_data.csv`

These observations will be used in the next stageto estimate unknown physical parameters, 
including thermal diffusivity, through inverse problem solving.

Note: The sensor observations are simulated using
the existing PINN predictions and are not real
hardware measurements.

## 2. Inverse Problem Implementation

The inverse problem module was introduced to allow the PINN to learn an unknown thermal property instead of relying only on a fixed value.

The following development work was completed:
- Updated the heat equation to accept a variable thermal diffusivity parameter.
- Created a learnable thermal diffusivity parameter using PyTorch.
- Integrated the learnable parameter with the physics-loss calculation.
- Tested automatic gradient calculation to confirm that the thermal parameter can be updated during training.
- Verified that the original PINN physics-loss calculation continues to work. The initial thermal diffusivity value is 0.001.

**Note:** The inverse parameter implementation has been tested, but estimation using sensor observations 
and parameter validation are planned for the nextdevelopment stages.

## 3. Inverse PINN Training Using Sensor Data

The inverse PINN training process was implemented using the previously generated simulated sensor observations.

The following work was completed:
- Loaded 126 simulated temperature observations from six virtual sensors.
- Loaded the previously trained PINN model.
- Integrated the learnable thermal diffusivity parameter into the training process.
- Trained the model for 100 epochs using data loss and physics loss.
- Monitored the estimated thermal diffusivity during training.
- Saved the trained inverse PINN model and training history.

**Training results:**

- Initial thermal diffusivity: `0.001`
- Final estimated thermal diffusivity: `0.000996735`
- Final data loss: `0.000020`
- Final physics loss: `0.000459`

**Generated files:**

- `outputs/models/inverse_pinn_model.pth`
- `outputs/reports/inverse_pinn_training_history.csv`

**Note:** The sensor observations are simulated using the existing PINN model with added noise. 
Therefore, the estimated diffusivity is a preliminary result from the inverse-training prototype and requires further validation.

## 4. Inverse PINN Validation and Model Comparison

The trained inverse PINN was evaluated using 500 test observations to compare its performance with the original PINN.

The following validation activities were completed:
- Loaded the original PINN and trained inverse PINN models.
- Evaluated both models using the same test dataset.
- Calculated MSE, MAE, RMSE and R².
- Compared the physics residual MSE of both models.
- Saved individual temperature predictions and model comparison results.

**Validation Results:**

| Metric | Original PINN | Inverse PINN |
|--------|-------------- |--------------|
| MSE    | 1.609852      | 1.897450     |
| MAE    | 0.961634      | 1.026770     |
| RMSE   | 1.268799      | 1.377479     |
| R²     | 0.996707      | 0.996118     |
| Physics Residual MSE | 0.000860 | 0.000905 |

**Observation:**

The original PINN achieved slightly better prediction accuracy and a lower physics residual than the inverse PINN.
The estimated thermal diffusivity after training was approximately `0.000996735`.

The inverse PINN training process was completed successfully, but its validation results did not show an improvement over the original model.

**Generated validation files:**

- `outputs/reports/inverse_pinn_validation_results.csv`
- `outputs/reports/inverse_pinn_test_predictions.csv`

**Conclusion:**

The inverse PINN training and validation pipeline has been implemented. 
Further improvements and independent parameter validation are required before considering the estimated thermal diffusivity physically reliable.

## Developer

**Manasvi Mandaliya**

Individual Internship Project – Infotact Solutions

