# Methodology

## 1. Study Area

- **Region**: Keonjhar–Sundergarh belt, Odisha, India (~50 × 50 km)
- **Coordinate Reference System**: WGS 84 (`EPSG:4326`) for vector/point storage and UTM Zone 45N (`EPSG:32645`) for metric distance buffering and raster analysis.

## 2. Data Collection & Preprocessing

1. **Satellite Imagery (Google Earth Engine)**:
   - **Sentinel-2 (Surface Reflectance)**: Cloud-masked median composite over the dry/low-cloud season to minimize atmospheric interference and vegetation canopy density.
   - **Landsat / ASTER**: Supplementary SWIR/TIR bands resampled and co-registered to the target analysis grid.
   - **SRTM DEM**: 30 m digital elevation model clipped to the study bounding box.
2. **Deposit Inventory**:
   - Collect verified manganese deposit coordinates (`label = 1`) from GSI Bhukosh, Indian Bureau of Mines, and USGS MRDS.
   - Generate non-deposit background points (`label = 0`) at least 2–3 km away from any known deposit.

## 3. Feature Engineering

The following predictive features will be extracted at each pixel and deposit/background location:

| Feature | Sensor / Source | Geological Rationale |
|---------|-----------------|----------------------|
| **Ferric Iron Ratio** (e.g., Red / Blue) | Sentinel-2 / Landsat | Highlights $\text{Fe}^{3+}$ oxide/hydroxide staining commonly associated with iron–manganese cappings |
| **Ferrous Iron Ratio** (e.g., SWIR1 / NIR + Red / Green) | Sentinel-2 / ASTER | Sensitive to $\text{Fe}^{2+}$-bearing silicates and weathered host rocks |
| **Clay / Hydroxyl Index** (e.g., SWIR1 / SWIR2) | Sentinel-2 / ASTER | Detects clay and hydroxyl alteration minerals in weathered zones |
| **NDVI** ((NIR - Red) / (NIR + Red)) | Sentinel-2 | Quantifies vegetation cover to account for canopy masking effects |
| **Elevation** | SRTM | Captures topographic controls on lateritic and supergene enrichment |
| **Slope** | SRTM (derived) | Distinguishes plateau/ridge surfaces from steep valleys and alluvial plains |

## 4. Model Training & Spatial Cross-Validation

- **Algorithms**:
  - **Random Forest Classifier**: Robust baseline for non-linear feature interactions and feature importance ranking.
  - **XGBoost Classifier**: Gradient-boosted trees to capture complex decision boundaries and handle class imbalance.
- **Spatial Cross-Validation**:
  - Standard random k-fold CV leaks spatial autocorrelation when nearby pixels share similar terrain and reflectance.
  - We will use **spatial block cross-validation** (e.g., dividing the 50 × 50 km area into spatial grid blocks or k-means spatial clusters) so that training and validation folds are geographically separated.

## 5. Evaluation Metrics

Model performance will be assessed across spatial CV folds using:

- **Precision**: Share of predicted prospective locations that correspond to actual known deposits.
- **Recall**: Share of known deposits successfully recovered by the model.
- **F1-Score**: Harmonic mean of precision and recall, balancing false positives and false negatives.
- **ROC-AUC**: Threshold-independent measure of ranking quality across continuous prospectivity probabilities.

## 6. Prospectivity Mapping & Shortfall Analysis

- **Prospectivity Heatmap**: Apply the best-performing model across the full study raster to output continuous probability scores, then classify into **Low**, **Medium**, and **High** prospectivity zones.
- **Shortfall Analysis**: Compile India's historical manganese production, consumption, and import time series from the Indian Minerals Yearbook to quantify the supply gap and project near-term shortfalls.
- **Streamlit Dashboard**: Integrate the interactive Folium prospectivity map, feature importance plots, and shortfall charts into a unified web interface.
