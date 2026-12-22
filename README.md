# Urban Waste Dynamics of NYC

Reproducible analytical pipeline for NYC DSNY (Department of Sanitation) truck-level waste collection data (~7.1M rows, 2003-2015). The project performs temporal clustering to identify areas with similar waste generation patterns and compares several forecasting models for predicting future tonnages.

## Research Objectives

1. **Temporal Clustering** - Identify DSNY districts and sections with similar weekly refuse generation patterns using multiple clustering methods (K-Means, DTW K-Means, Hierarchical, DBSCAN)
2. **Tonnage Forecasting** - Compare classical, ML, and deep learning models (SARIMA, Prophet, XGBoost, LightGBM, LSTM) for 52-week-ahead forecasts of weekly refuse tonnage per district. The models are compared side by side; no combined (ensemble) forecast is built.
3. **Spatial Analysis** - Map waste generation intensity and cluster assignments across NYC. Census tract population is interpolated to DSNY sections and saved alongside the geometries; per-capita normalization of tonnage is not implemented yet.

## Data

The pipeline analyzes the `workcomp_extract.csv` dataset containing individual truck load records with tonnage, district/section codes, material type, and timestamps. Three primary waste streams are tracked:

| Code | Stream | Description |
|------|--------|-------------|
| 01 | Refuse | Curbside household collection |
| 31 | Paper | Newspaper / magazines / corrugated |
| 33 | MGP | Metal / glass / plastic recycling |

Data is aggregated to weekly totals (ISO weeks, Monday start) by district and section on a gap-free weekly grid, with rolling averages (4-week, 13-week, 52-week) computed for trend analysis. `tons_total` is the sum of these three streams only, not all DSNY tonnage.

District codes are derived from the normalized section code (section code minus its last digit, e.g. `BKN011` → `BKN01`), so district labels, section labels and the DSNY shapefile always agree. The raw district code is kept as `District_Code_Raw`.

## Project Structure

```
.
├── Makefile                          # Pipeline orchestration
├── requirements.txt                  # Pinned dependencies
├── .env.example                      # Template for .env (Census API key)
├── tests/                            # Unit tests on synthetic data (make test)
├── src/
│   ├── config.py                     # Paths, material codes, constants
│   ├── processing/
│   │   ├── clean.py                  # Raw CSV → cleaned parquet
│   │   ├── aggregate.py              # Weekly aggregation by district/section
│   │   └── spatial.py                # Shapefile processing + Census population
│   ├── analysis/
│   │   ├── clustering.py             # K-Means, DTW, Hierarchical, DBSCAN
│   │   ├── prediction.py             # SARIMA, Prophet, XGBoost, LightGBM, LSTM
│   │   └── evaluation.py             # Shared metrics (silhouette, RMSE, etc.)
│   └── visualization/
│       ├── timeseries.py             # Time series and seasonal plots
│       ├── spatial.py                # Choropleth maps + interactive Folium
│       └── comparison.py             # Model/cluster comparison charts
├── notebooks/
│   ├── 01_eda_raw_data.ipynb         # Raw data profiling
│   ├── 02_eda_processed.ipynb        # Processed data exploration
│   ├── 03_clustering_exploration.ipynb
│   ├── 04_prediction_exploration.ipynb
│   └── 05_spatial_exploration.ipynb
├── data/
│   ├── processed/                    # Cleaned parquet files (generated)
│   ├── spatial/                      # GeoDataFrames with population (generated)
│   └── dev/                          # Same layout, dev-mode runs only
├── outputs/
│   ├── figures/                      # Static plots
│   ├── interactive/                  # Folium HTML maps
│   ├── models/                       # Saved model checkpoints
│   ├── results/                      # Cluster assignments, metrics, predictions
│   └── dev/                          # Same layout, dev-mode runs only
├── resources/                        # Source data and reference materials (not tracked)
│   └── DSNY/                         # Raw CSV, shapefiles
└── logs/                             # Pipeline logs (logs/dev/ for dev-mode runs)
```

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the DSNY source data in `resources/DSNY/`:
- `workcomp_extract.csv` (raw truck load data)
- `DSNY_Sections/` (section boundary shapefile)
- `DSNY_Citywide_collection_frequencies/` (collection schedule shapefile, optional)

The material type code mapping is hardcoded in `src/config.py` (transcribed from `Material_codes.xlsx`, which is not read by the pipeline).

### External services

`make spatial` downloads tract population and tract boundaries, so it needs network access:

| Service | Used for | Credentials |
|---------|----------|-------------|
| Census Data API (`api.census.gov`, ACS 5-year, table B01001) | Tract population | **API key required.** Free signup at https://api.census.gov/data/key_signup.html |
| Census TIGERweb (`tigerweb.geo.census.gov`) | Tract boundaries | None |

Copy `.env.example` to `.env` and set `CENSUS_API_KEY`. `.env` is git-ignored. Without a key the stage still writes the section geometries but skips the population join and logs an error; the rest of the pipeline does not depend on population.

## Usage

The pipeline is driven by Make targets with file-based dependency tracking:

```bash
make all          # Run full pipeline (process → spatial → cluster → predict → visualize)
make dev          # Same pipeline on a subset of districts (fast iteration)
make test         # Unit tests on synthetic data
make process      # Clean raw CSV and aggregate weekly
make spatial      # Process shapefiles and fetch Census population
make cluster      # Run all clustering methods
make predict      # Run the forecasting model comparison
make visualize    # Generate all figures and interactive maps
make clean-dev    # Remove dev-run outputs only
make clean        # Remove all generated files
```

### Pipeline Stages

1. **Process** - Reads the 2.3GB CSV in chunks, strips whitespace, removes invalid records (placeholder truck IDs, null dates, non-positive tonnage), filters to primary streams, normalizes section codes to shapefile naming, derives district codes from them, and saves as parquet. Aggregates to weekly totals at district and section levels; weeks with no recorded loads inside a unit's observed span are filled with 0 tons.

2. **Spatial** - Loads DSNY section boundary shapefiles, fetches ACS 5-year tract population (2006–2010 by default, `CENSUS_ACS_YEAR` in `src/config.py`), and assigns it to sections by area-weighted interpolation. Weights are normalized by each tract's area inside the section layer, so residents of tracts whose polygons extend over water are not lost.

3. **Cluster** - Builds a feature matrix from the weekly **refuse** series (z-scored per unit; units observed in fewer than 80% of weeks are dropped) and runs four clustering methods at both district and section levels. All methods are scored on that same matrix with Euclidean silhouette, Calinski-Harabasz, and Davies-Bouldin indices so the scores are comparable. Method-specific details:
   - K-Means is fitted in PCA space (95% variance); k chosen by silhouette.
   - DTW K-Means chooses k by a silhouette computed from DTW distances (reported as `silhouette_dtw`).
   - DBSCAN takes eps from the knee of the sorted k-distance curve; its scores exclude noise points and should be read together with `n_noise`.
   - A warning is logged when a method's best k falls on the edge of the search range (2–15).

4. **Predict** - Fits five models per the same protocol: train on everything before the last 52 weeks, then forecast all 52 held-out weeks from that single origin. No model receives observed test-period values as inputs; XGBoost, LightGBM and the LSTM forecast recursively, feeding their own predictions back in as lags. SARIMA and Prophet are fitted per district; the gradient boosting models and the LSTM are global models across districts. Evaluates with RMSE, MAE, MAPE, and R² pooled over districts. `prediction_by_district.csv` holds per-district metrics for the model with the lowest pooled test RMSE (a description of the test results, not a model-selection procedure).

5. **Visualize** - Generates static time series plots, choropleth maps, interactive Folium maps, cluster comparison charts, and forecast diagnostics from the saved results.

### Development Mode

`make dev` (or `DEV_MODE=1` with any target) keeps every record for an evenly spaced subset of 10 districts (`DEV_N_DISTRICTS`), so dev series have true tonnages. Dev runs read and write `data/dev/`, `outputs/dev/` and `logs/dev/` and never touch full-run outputs; `data/spatial/` is shared because it does not depend on the sample. Every log states `Dev mode: True/False`.

### Runtime

On an Apple Silicon laptop the full pipeline takes roughly an hour and a half, dominated by per-district SARIMA with a 52-week season and DTW K-Means at section level. No cluster job is needed at this scale.

## Notebooks

The Jupyter notebooks are designed for interactive exploration after running the pipeline:

| Notebook | Prerequisites | Purpose |
|----------|--------------|---------|
| `01_eda_raw_data` | Raw CSV | Column profiling, data quality, temporal coverage |
| `02_eda_processed` | `make process` | Time series patterns, seasonality, correlations |
| `03_clustering_exploration` | `make cluster` | Silhouette analysis, cluster centers, dendrograms |
| `04_prediction_exploration` | `make predict` | Model comparison, error analysis, feature importance |
| `05_spatial_exploration` | `make spatial` + `make cluster` | Interactive maps, spatial autocorrelation (Moran's I, via `esda`) |

```bash
jupyter lab notebooks/
```

The notebooks read the full-run directories. Outputs currently saved in notebooks 02–04 predate the fixes described under Results and should be re-run; notebook 05 has not been executed.

## Key Dependencies

- **Data**: pandas, pyarrow, numpy
- **Clustering**: scikit-learn, tslearn (DTW), scipy
- **Forecasting**: statsmodels, pmdarima, prophet, xgboost, lightgbm, torch
- **Spatial**: geopandas, folium, libpysal, esda, requests (Census API)
- **Visualization**: matplotlib, seaborn

See `requirements.txt` for the full pinned dependency list.

## Reproducibility

- Random seed set globally (`RANDOM_SEED = 42`) across Python, NumPy, and PyTorch
- PyTorch code is device-agnostic (auto-detects MPS / CUDA / CPU). LSTM results are not bit-for-bit reproducible across devices, and MPS/CUDA runs can differ slightly between runs
- Environment: Python 3.14, versions pinned in `requirements.txt`
- All intermediate outputs saved as parquet for reproducible downstream stages
- Visualization is fully separated from analysis (reads saved results)
