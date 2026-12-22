# Status (2026-11-11)

## Current state
Pipeline code (src/, Makefile, notebooks 01-05) runs end to end, but **every artifact on disk
(data/processed, outputs/, logs/) is from a `DEV_MODE=1` run on 2026-02-16/17**. No full-data run
exists, so there are no reportable results yet.

## This session: full review, no code changed
Findings, in priority order (details in the session reply):

1. Outputs are dev-mode only. Dev mode samples 10% of truck loads before summing, so weekly tonnages
   are ~10% of true values and noisy. Silhouettes (0.00-0.03) and forecast scores (R2 ~0.5, MAPE ~40%)
   reflect that sampling, not the data.
2. `make all` after `make dev` rebuilds nothing (same output paths, targets look up to date).
   `make clean` is required first.
3. `clean_district_code` is written for section codes but is also applied to `District_Code`,
   producing labels such as `BKSE09`, `BKSW06`, `BXW03`. Some are also wrong: BKE09/16/17 become
   `BKSE..` while their sections are mapped to `BKN...`.
4. District maps join on `Section_Code.str[:4]`, which matches only Manhattan, Queens and Staten
   Island. Brooklyn and the Bronx (30 of 59 districts) are gray in `prediction_error_map.png`,
   `cluster_maps_district.png` and `cluster_map_district.html`.
5. Forecast comparison is not like for like: SARIMA/Prophet forecast 52 weeks ahead; XGBoost,
   LightGBM and LSTM predict one week ahead from observed test-period lags.
6. Clustering metrics are not comparable across methods (K-Means scored in PCA space, DTW scored
   with Euclidean silhouette, DBSCAN scored without noise points). DBSCAN eps heuristic degenerates
   (1 cluster, 44/59 noise at district level).
7. README overstates: no ensemble is built, no per-capita normalization exists, multi-stream
   clustering is defined but unused, Moran's I needs `esda` (not in requirements) and notebook 05
   has never been executed. README has no results section and no Census API note.
8. Population interpolation loses ~6% of NYC population (7.94M vs ~8.4M), likely tract polygons
   extending over water. cenpy call always fails; the direct Census API fallback is what runs.
9. Missing weeks are not reindexed, so lags, rolling windows and LSTM sequences count rows, not weeks.

## Unresolved from 2026-11-10 session
- `notebooks/06_pca_temporal_patterns.ipynb` (PCA on weeks x districts, 603 weeks, 63 districts from the
  raw CSV) was recorded as completed, but **the file is not in the repo, checkpoints or Trash**.
  Its reported findings (PC1 63% citywide/annual, PC2 11% 2003-06 shift, PC3 6% Manhattan/Bronx vs
  Queens/SI seasonality, PC4 3% Bronx West vs Manhattan East) cannot be reproduced until it is recovered or rewritten.

## Left to do
- Fix items 3-5, then `make clean && make all` for a full-data run (SARIMA with m=52 took ~9 h on
  59 districts in dev mode; consider running on NVWulf or replacing with a cheaper seasonal model).
- Give dev runs a separate output directory.
- Add results to README once a full run exists; add a `test` target.
