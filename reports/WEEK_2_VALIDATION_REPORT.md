
# AeroTwin – Week 2 Technical Validation Report

## 1. Purpose

This report documents the validation of PINN-generated temperature data and its integration with the React and Three.js visualization.

## 2. CSV Data Validation

The frontend CSV file `temperature_heatmap_data.csv` was checked.

| Validation Parameter | Observed Result |
|---|---:|
| Total records | 8,000 |
| Unique X coordinates | 20 |
| Unique Y coordinates | 20 |
| Unique Z coordinates | 20 |
| Fixed prediction time | 0.5 |
| Missing values | 0 |
| Minimum predicted temperature | 290.19388 |
| Maximum predicted temperature | 388.02118 |

**Result:** The CSV contains 8,000 records representing a complete 20 × 20 × 20 coordinate grid, with no missing values.

## 3. CSV Coordinate Ordering

The Python heatmap generation script uses NumPy's default `meshgrid` configuration.

The frontend CSV index calculation was updated to:

```javascript
const index = iy * 400 + ix * 20 + iz;
```

This matches the flattening order used to generate the CSV.

## 4. Blade Vertex Mapping

The frontend originally used manually assumed coordinate limits to map blade vertices to the prediction grid.

This was updated to calculate the actual bounding box of the generated blade geometry and normalize its vertex coordinates to the 20 × 20 × 20 prediction grid.

The updated mapping provides a consistent normalized visualization mapping.

## 5. Frontend Functional Testing

The updated application was tested using the local Vite development server.

| Test | Result |
|---|---|
| 3D blade rendering | Passed |
| Temperature-based vertex colouring | Passed visually |
| Temperature legend | Passed |
| Mouse drag rotation | Passed |
| Mouse scroll zoom | Passed |

## 6. Validation Findings

- The prediction CSV passed the completeness checks.
- The CSV ordering correction was applied.
- The blade mapping was updated to use normalized geometry coordinates.
- The React and Three.js visualization continued to render after the changes.
- The temperature legend and interactive controls remained functional.

## 7. Limitations

The turbine blade is procedurally generated and is not based on calibrated real-world turbine geometry.

The PINN predictions are generated on a synthetic normalized coordinate grid. Mapping these values onto the blade provides a visualization prototype; it does not prove that each vertex represents a physically accurate temperature at a real turbine location.

The validation performed here checks data completeness, indexing consistency and frontend functionality. It is not a full physical validation of the turbine temperature field.

## 8. Conclusion

The CSV data validation and frontend functional tests were completed successfully. The coordinate indexing and normalized blade mapping were updated, and the 3D visualization continued to work with temperature-based colouring and interactive controls.

The Week 2 visualization prototype is ready for demonstration, with physical geometry calibration and more rigorous spatial validation remaining as future improvements.
