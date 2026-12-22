.PHONY: all dev test process spatial cluster predict visualize clean clean-dev help

PYTHON = .venv/bin/python

# Dev runs (DEV_MODE=1) read and write their own directories, mirroring
# src/config.py, so they never shadow or block a full-data run.
ifeq ($(DEV_MODE),1)
PROCESSED = data/dev/processed
RESULTS   = outputs/dev/results
else
PROCESSED = data/processed
RESULTS   = outputs/results
endif
SPATIAL = data/spatial

# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
all: process spatial cluster predict visualize

# ---------------------------------------------------------------------------
# Development mode (subset of districts, outputs under data/dev, outputs/dev, logs/dev)
# ---------------------------------------------------------------------------
dev:
	DEV_MODE=1 $(MAKE) all

# ---------------------------------------------------------------------------
# Unit tests (synthetic data only; no project data is read)
# ---------------------------------------------------------------------------
test:
	DEV_MODE=1 $(PYTHON) -m unittest discover -s tests -v

# ---------------------------------------------------------------------------
# Stage 1: Data processing
# ---------------------------------------------------------------------------
process: $(PROCESSED)/waste_clean.parquet $(PROCESSED)/weekly_district.parquet

$(PROCESSED)/waste_clean.parquet: resources/DSNY/workcomp_extract.csv src/processing/clean.py src/config.py
	$(PYTHON) -m src.processing.clean

$(PROCESSED)/weekly_district.parquet: $(PROCESSED)/waste_clean.parquet src/processing/aggregate.py
	$(PYTHON) -m src.processing.aggregate

# Written by the same aggregate run as the district file
$(PROCESSED)/weekly_section.parquet: $(PROCESSED)/weekly_district.parquet
	@test -f $@

# ---------------------------------------------------------------------------
# Stage 2: Spatial data processing (needs network access to the Census API)
# ---------------------------------------------------------------------------
spatial: $(SPATIAL)/dsny_sections.parquet

$(SPATIAL)/dsny_sections.parquet: resources/DSNY/DSNY_Sections/DSNY_sections.shp src/processing/spatial.py src/config.py
	$(PYTHON) -m src.processing.spatial

# ---------------------------------------------------------------------------
# Stage 3: Clustering analysis
# ---------------------------------------------------------------------------
cluster: $(RESULTS)/cluster_metrics.csv

$(RESULTS)/cluster_metrics.csv: $(PROCESSED)/weekly_district.parquet $(PROCESSED)/weekly_section.parquet src/analysis/clustering.py src/analysis/evaluation.py
	$(PYTHON) -m src.analysis.clustering

# ---------------------------------------------------------------------------
# Stage 4: Prediction analysis
# ---------------------------------------------------------------------------
predict: $(RESULTS)/prediction_results.parquet

$(RESULTS)/prediction_results.parquet: $(PROCESSED)/weekly_district.parquet src/analysis/prediction.py src/analysis/evaluation.py
	$(PYTHON) -m src.analysis.prediction

# ---------------------------------------------------------------------------
# Stage 5: Visualizations (read saved results only)
# ---------------------------------------------------------------------------
visualize: $(RESULTS)/cluster_metrics.csv $(RESULTS)/prediction_results.parquet $(SPATIAL)/dsny_sections.parquet
	$(PYTHON) -m src.visualization.timeseries
	$(PYTHON) -m src.visualization.spatial
	$(PYTHON) -m src.visualization.comparison

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
clean-dev:
	rm -rf data/dev outputs/dev logs/dev

clean: clean-dev
	rm -rf data/processed/* data/spatial/* outputs/figures/* outputs/interactive/* outputs/models/* outputs/results/* logs/*

help:
	@echo "Available targets:"
	@echo "  make all        — Run full pipeline (process → spatial → cluster → predict → visualize)"
	@echo "  make dev        — Same pipeline on a subset of districts; writes to data/dev, outputs/dev, logs/dev"
	@echo "  make test       — Unit tests on synthetic data"
	@echo "  make process    — Clean raw CSV and aggregate weekly"
	@echo "  make spatial    — Process shapefiles and fetch Census population (needs network)"
	@echo "  make cluster    — Run all clustering methods"
	@echo "  make predict    — Run forecasting model comparison"
	@echo "  make visualize  — Generate all figures and interactive maps"
	@echo "  make clean-dev  — Remove dev-run outputs only"
	@echo "  make clean      — Remove all generated files"
