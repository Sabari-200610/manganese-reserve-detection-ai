# 5-Week Project Roadmap

## Week 1: Setup, Literature Review & Data Acquisition
- [ ] Verify exact bounding box coordinates for the Keonjhar–Sundergarh study belt
- [ ] Authenticate Google Earth Engine and test data access
- [ ] Collect known manganese deposit coordinates from GSI Bhukosh, IBM, and USGS MRDS
- [ ] Gather India manganese production, consumption, and import statistics from the Indian Minerals Yearbook

## Week 2: Preprocessing & Feature Extraction
- [ ] Implement Sentinel-2 cloud masking and dry-season composite export in `src/data_collection.py`
- [ ] Acquire SRTM DEM and optional ASTER/Landsat layers for the study area
- [ ] Implement spectral indices (ferric/ferrous iron, clay/hydroxyl, NDVI) and terrain features (elevation, slope) in `src/feature_extraction.py`
- [ ] Generate spatially buffered (`>= 2-3 km`) non-deposit points and build `data/processed/labels.csv`

## Week 3: Model Training & Spatial Validation
- [ ] Implement spatial block cross-validation in `src/train_model.py`
- [ ] Train and tune Random Forest and XGBoost classifiers
- [ ] Evaluate models using Precision, Recall, F1-Score, and ROC-AUC
- [ ] Inspect feature importances and perform error analysis

## Week 4: Prospectivity Mapping & Shortfall Analysis
- [ ] Implement full-raster inference and High/Medium/Low thresholding in `src/predict_map.py`
- [ ] Export prospectivity GeoTIFF and summary statistics to `results/`
- [ ] Implement India production-vs-demand shortfall analysis in `src/shortfall_analysis.py`
- [ ] Generate shortfall visualizations and trend summaries

## Week 5: Streamlit Dashboard & Final Documentation
- [ ] Build interactive Folium prospectivity map and shortfall charts in `app/app.py`
- [ ] Validate end-to-end reproducibility and clean up notebooks
- [ ] Update `README.md` and `docs/` with final findings, metrics, and limitations
- [ ] Prepare final project report and presentation
