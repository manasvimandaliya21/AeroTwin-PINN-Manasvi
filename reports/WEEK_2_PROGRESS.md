
# AeroTwin – Week 2 Progress Report

## 1. Week 2 Objective

The objective of Week 2 was to evaluate the trained PINN model on unseen points, generate temperature distribution data and integrate the predictions into an interactive 3D visualization.

## 2. DeepXDE Implementation

- Set up DeepXDE with the PyTorch backend.
- Explored a heat-equation PINN implementation using DeepXDE.
- Executed the DeepXDE model training prototype.
- Generated prediction output for further analysis.

## 3. Unseen-Point Physics Validation

- Generated 2,000 new spatial evaluation points.
- Used a separate random seed (123) for the unseen-point evaluation.
- Compared the baseline model and PINN using physics residual measurements.

### Validation Results

| Metric | Baseline | PINN |
|---|---:|---:|
| Physics Residual MSE | 0.001343 | 0.000885 |
| Mean Absolute Residual | 0.028731 | 0.023158 |
| Maximum Absolute Residual | 0.128433 | 0.117003 |

The PINN achieved approximately 34.1% lower physics residual MSE than the baseline on the evaluated unseen points.

These results indicate improved physics consistency on the tested points, not proof of generalisation across every possible spatial location.

## 4. 3D Temperature Heatmap Generation

- Generated a 20 × 20 × 20 spatial grid.
- Produced 8,000 temperature predictions.
- Used a fixed normalized time value of 0.5.
- Exported the spatial coordinates and predicted temperatures to a CSV file.
- Generated a 3D temperature heatmap using Matplotlib.

## 5. React and Three.js Integration

- Connected the generated temperature prediction CSV to the React frontend.
- Created a procedural 3D turbine blade using Three.js.
- Applied temperature-based vertex colours.
- Added a temperature legend displaying five values.
- Implemented interactive rotation, zoom and pan controls.

## 6. Frontend Data and Mapping Validation

The frontend CSV was checked and produced the following results:

| Check | Result |
|---|---:|
| Total records | 8,000 |
| Unique X coordinates | 20 |
| Unique Y coordinates | 20 |
| Unique Z coordinates | 20 |
| Prediction time | 0.5 |
| Missing values | 0 |
| Minimum temperature | 290.19388 |
| Maximum temperature | 388.02118 |

The CSV ordering was corrected in the frontend to match the default NumPy meshgrid flattening order.

The blade vertex mapping was also updated to use the generated geometry's bounding box and normalized coordinates.

## 7. Frontend Testing

The updated visualization was tested in the browser.

- 3D blade rendering: Passed.
- Temperature-based colouring: Passed visually.
- Five-value temperature legend: Passed.
- Mouse rotation: Passed.
- Scroll zoom: Passed.

## 8. Week 2 Outcome

Completed unseen-point physics residual evaluation, DeepXDE implementation exploration, 3D temperature heatmap generation, React and Three.js integration, CSV completeness checks and frontend interaction testing.

## 9. Technical Limitations and Future Improvements

- The blade is procedurally generated and is not calibrated to real turbine dimensions.
- The normalized mapping is intended for visualization and does not establish real-world physical temperature accuracy.
- Explicit initial and boundary condition losses have not yet been fully implemented in the original model.
- Further improvements can include physical geometry calibration and more rigorous spatial validation.
