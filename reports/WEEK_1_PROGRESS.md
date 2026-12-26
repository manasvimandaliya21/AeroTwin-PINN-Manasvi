
# AeroTwin – Week 1 Progress Report

## 1. Project Overview

AeroTwin is a Physics-Informed Neural Network (PINN) project developed to predict temperature using spatial coordinates and time. The project combines neural network-based prediction with physics-based evaluation.

## 2. Dataset Generation and Preparation

- Generated a synthetic temperature dataset containing 2,500 records.
- Used X, Y and Z spatial coordinates and time as input features.
- Used temperature as the prediction target.
- Prepared training and testing datasets.
- Divided the dataset into 2,000 training records and 500 testing records.

## 3. Data Preprocessing

- Prepared input features and target temperature values for model training.
- Applied the scaling used by the model.
- Prepared the processed datasets for PyTorch training and evaluation.

## 4. Baseline Neural Network Development

- Developed a temperature prediction model using PyTorch.
- Implemented an architecture with four input features.
- Used three hidden layers containing 32 neurons each.
- Used the Tanh activation function and one output neuron.
- Trained the model to predict temperature from spatial coordinates and time.

## 5. Physics-Informed Neural Network Development

- Introduced a physics-based loss component using the heat equation.
- Used thermal diffusivity (ALPHA = 0.001).
- Compared the baseline neural network with the physics-informed model.
- Evaluated physics residuals to examine how closely the predictions followed the heat equation.

## 6. Training and Evaluation Outputs

Generated and saved:
- Trained model checkpoint.
- Training loss records.
- Prediction results.
- Evaluation results.
- Actual versus predicted temperature plot.
- Training loss plot.
- Physics residual comparison.
- Model performance comparison.

## 7. Initial Model Comparison

The initial physics residual comparison showed:

| Metric | Baseline | PINN |
|---|---:|---:|
| Physics Residual MSE | 0.001222 | 0.000817 |

The PINN achieved approximately 33.2% lower physics residual MSE than the baseline.

The PINN also achieved lower MAE, while the baseline performed better on MSE, RMSE and slightly on R². This showed the importance of evaluating both prediction accuracy and physics consistency.

## 8. Week 1 Outcome

Completed synthetic dataset preparation, preprocessing, baseline neural network development, physics-informed model development, training and initial model comparison.

The trained models and generated outputs established the foundation for further validation and visualization in Week 2.

## 9. Future Development

Further work includes unseen-point validation, temperature heatmap generation, 3D visualization and improvements to physics-based constraints.
