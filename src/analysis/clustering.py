"""
Temporal clustering pipeline.

Runs multiple clustering algorithms on weekly waste time series at both
district and section levels. Compares K-Means, DTW K-Means, Hierarchical,
and DBSCAN.

Usage:
    python -m src.analysis.clustering
"""

import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import cdist_dtw

from src.analysis.evaluation import compute_cluster_metrics, silhouette_by_k
from src.config import (
    DATA_PROCESSED,
    DEV_MODE,
    RANDOM_SEED,
    RESULTS_DIR,
    STREAM_COL_NAMES,
    set_seeds,
    setup_logging,
)

logger = setup_logging("clustering")

K_RANGE = range(2, 16)
DBSCAN_MIN_SAMPLES = 3


# ---------------------------------------------------------------------------
# Feature matrix construction
# ---------------------------------------------------------------------------

def build_feature_matrix(
    df: pd.DataFrame,
    group_col: str,
    stream_col: str = "tons_refuse",
) -> tuple[np.ndarray, list[str]]:
    """
    Build a feature matrix where each row is a district/section and each
    column is a weekly tonnage value.

    Parameters
    ----------
    df : weekly aggregated DataFrame
    group_col : 'District_Code' or 'Section_Code'
    stream_col : which waste stream column to use

    Returns
    -------
    X : (n_groups, n_weeks) array, z-score normalized per row
    group_ids : list of group identifiers in row order
    """
    # Pivot: rows=groups, columns=weeks
    pivot = df.pivot_table(
        index=group_col,
        columns="week_start",
        values=stream_col,
        aggfunc="sum",
        fill_value=0,
    )

    # Drop groups with too many missing weeks (< 80% coverage)
    min_weeks = int(pivot.shape[1] * 0.80)
    valid_mask = (pivot > 0).sum(axis=1) >= min_weeks
    n_dropped = (~valid_mask).sum()
    if n_dropped > 0:
        logger.info(f"  Dropping {n_dropped} groups with <80% weekly coverage")
    pivot = pivot[valid_mask]

    group_ids = pivot.index.tolist()
    X = pivot.values.astype(float)

    # Z-score normalize each row (each district's time series)
    scaler = StandardScaler()
    X = scaler.fit_transform(X.T).T  # normalize per row

    return X, group_ids


def build_multistream_features(
    df: pd.DataFrame,
    group_col: str,
) -> tuple[np.ndarray, list[str]]:
    """
    Build a feature matrix concatenating all three waste streams.

    Returns (n_groups, n_weeks * 3) array.
    """
    matrices = []
    for stream_col in STREAM_COL_NAMES.values():
        X, group_ids = build_feature_matrix(df, group_col, stream_col)
        matrices.append(X)

    # Concatenate along feature axis
    X_combined = np.hstack(matrices)
    return X_combined, group_ids


# ---------------------------------------------------------------------------
# Clustering methods
#
# Every method is scored on the same row-z-scored matrix X with Euclidean
# silhouette / Calinski-Harabasz / Davies-Bouldin, so the numbers in
# cluster_metrics.csv are comparable across methods. DTW K-Means additionally
# reports (and selects k by) a silhouette computed from DTW distances.
# ---------------------------------------------------------------------------

def _k_candidates(n_samples: int, k_range: range = K_RANGE) -> list[int]:
    """Values of k that are valid for n_samples (silhouette needs k <= n - 1)."""
    return [k for k in k_range if k <= n_samples - 1]


def _warn_if_boundary(method: str, best_k: int, ks: list[int]) -> None:
    """A best k at the edge of the search range is not a real optimum."""
    if len(ks) > 1 and best_k in (ks[0], ks[-1]):
        logger.warning(
            f"    {method}: best k={best_k} is at the edge of the search range "
            f"[{ks[0]}, {ks[-1]}]; treat it as 'no clear optimum'"
        )


def _best_k(sil_df: pd.DataFrame, col: str = "silhouette") -> tuple[int, float]:
    idx = sil_df[col].idxmax()
    return int(sil_df.loc[idx, "k"]), float(sil_df.loc[idx, col])


def run_kmeans(X: np.ndarray, k_range: range = K_RANGE) -> dict:
    """K-Means fitted in PCA space (95% variance), scored on X."""
    logger.info("  Running K-Means...")

    pca = PCA(n_components=0.95, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X)
    logger.info(f"    PCA: {X.shape[1]} features → {X_pca.shape[1]} components (95% var)")

    ks = _k_candidates(X.shape[0], k_range)
    sil_results = silhouette_by_k(X_pca, ks, X_score=X)
    best_k, best_sil = _best_k(sil_results)
    logger.info(f"    Best k={best_k} (silhouette={best_sil:.3f})")
    _warn_if_boundary("K-Means", best_k, ks)

    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_SEED)
    labels = km.fit_predict(X_pca)
    metrics = compute_cluster_metrics(X, labels)
    metrics["best_k"] = best_k
    metrics["method"] = "KMeans"

    return {"labels": labels, "metrics": metrics, "sil_by_k": sil_results}


def run_dtw_kmeans(X: np.ndarray, k_range: range = K_RANGE) -> dict:
    """Time Series K-Means with DTW distance (tslearn); k chosen by DTW silhouette."""
    logger.info("  Running DTW K-Means...")

    # Reshape for tslearn: (n_samples, n_timesteps, 1). X is already z-scored per row.
    X_ts = X.reshape(X.shape[0], X.shape[1], 1)

    # Pairwise DTW distances, computed once and reused for every k
    logger.info("    Computing pairwise DTW distance matrix...")
    D = cdist_dtw(X_ts, n_jobs=-1)
    np.fill_diagonal(D, 0.0)

    def fit(k: int, max_iter: int) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TimeSeriesKMeans(
                n_clusters=k,
                metric="dtw",
                max_iter=max_iter,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            return model.fit_predict(X_ts)

    def dtw_silhouette(labels: np.ndarray) -> float:
        if len(set(labels)) < 2:
            return np.nan
        return float(silhouette_score(D, labels, metric="precomputed"))

    ks = _k_candidates(X.shape[0], k_range)
    rows = []
    for k in tqdm(ks, desc="    DTW k-search"):
        labels = fit(k, max_iter=30)
        rows.append({
            "k": k,
            "silhouette": compute_cluster_metrics(X, labels)["silhouette"],
            "silhouette_dtw": dtw_silhouette(labels),
        })
    sil_results = pd.DataFrame(rows)

    if sil_results["silhouette_dtw"].notna().any():
        best_k, best_sil = _best_k(sil_results, "silhouette_dtw")
    else:
        best_k, best_sil = ks[0], np.nan
    logger.info(f"    Best k={best_k} (DTW silhouette={best_sil:.3f})")
    _warn_if_boundary("DTW K-Means", best_k, ks)

    labels = fit(best_k, max_iter=50)
    metrics = compute_cluster_metrics(X, labels)
    metrics["silhouette_dtw"] = dtw_silhouette(labels)
    metrics["best_k"] = best_k
    metrics["method"] = "DTW_KMeans"

    return {"labels": labels, "metrics": metrics, "sil_by_k": sil_results}


def run_hierarchical(X: np.ndarray, k_range: range = K_RANGE) -> dict:
    """Agglomerative hierarchical clustering with Ward linkage."""
    logger.info("  Running Hierarchical clustering...")

    Z = linkage(X, method="ward")

    ks = _k_candidates(X.shape[0], k_range)
    rows = []
    for k in ks:
        labels = fcluster(Z, t=k, criterion="maxclust")
        rows.append({"k": k, "silhouette": compute_cluster_metrics(X, labels)["silhouette"]})
    sil_results = pd.DataFrame(rows)

    best_k, best_sil = _best_k(sil_results)
    logger.info(f"    Best k={best_k} (silhouette={best_sil:.3f})")
    _warn_if_boundary("Hierarchical", best_k, ks)

    labels = fcluster(Z, t=best_k, criterion="maxclust")
    metrics = compute_cluster_metrics(X, labels)
    metrics["best_k"] = best_k
    metrics["method"] = "Hierarchical"

    return {"labels": labels, "metrics": metrics, "sil_by_k": sil_results, "linkage": Z}


def knee_point(sorted_values: np.ndarray) -> int:
    """
    Index of the knee of an increasing curve: the point furthest below the
    straight line joining its first and last values (the 'kneedle' rule).
    """
    y = np.asarray(sorted_values, dtype=float)
    n = len(y)
    span = y[-1] - y[0]
    if n < 3 or span <= 0:
        return n // 2
    x = np.linspace(0.0, 1.0, n)
    return int(np.argmax(x - (y - y[0]) / span))


def run_dbscan(X: np.ndarray, min_samples: int = DBSCAN_MIN_SAMPLES) -> dict:
    """DBSCAN with eps taken from the knee of the sorted k-distance curve."""
    logger.info("  Running DBSCAN...")

    # Distance to the min_samples-th neighbour (the point itself counts,
    # matching sklearn's definition of min_samples)
    k = min(min_samples, X.shape[0])
    distances, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    k_dists = np.sort(distances[:, -1])

    knee_idx = knee_point(k_dists)
    eps = float(k_dists[knee_idx])
    logger.info(f"    Auto eps={eps:.3f} (knee at index {knee_idx} of {len(k_dists)})")

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)

    n_clusters = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())
    logger.info(f"    Found {n_clusters} clusters, {n_noise} noise points")
    if n_clusters < 2:
        logger.warning("    DBSCAN found fewer than 2 clusters; its metrics are undefined")

    # Scores exclude noise points, so read them together with n_noise
    metrics = compute_cluster_metrics(X, labels)
    metrics["eps"] = eps
    metrics["n_noise"] = n_noise
    metrics["method"] = "DBSCAN"

    return {"labels": labels, "metrics": metrics}


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def cluster_level(
    df: pd.DataFrame,
    group_col: str,
    level_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run all clustering methods for a single aggregation level and save the
    per-level artifacts (silhouette curves, linkage, feature matrix).

    Returns (assignments, metrics); both empty if there are too few groups.
    """
    logger.info(f"\n{'='*40}")
    logger.info(f"Clustering at {level_name} level ({group_col})")

    # Build feature matrix (refuse stream only)
    X, group_ids = build_feature_matrix(df, group_col, "tons_refuse")
    logger.info(f"Feature matrix: {X.shape} (groups × weeks)")

    if X.shape[0] < 5:
        logger.warning(f"Too few groups ({X.shape[0]}) for meaningful clustering")
        return pd.DataFrame(), pd.DataFrame()

    # Run all methods
    results = {}
    results["kmeans"] = run_kmeans(X)
    results["dtw_kmeans"] = run_dtw_kmeans(X)
    results["hierarchical"] = run_hierarchical(X)
    results["dbscan"] = run_dbscan(X)

    # Build assignments DataFrame
    assignments = pd.DataFrame({group_col: group_ids})
    for method_name, result in results.items():
        assignments[f"cluster_{method_name}"] = result["labels"]

    # Build metrics comparison
    metrics_rows = []
    for method_name, result in results.items():
        row = result["metrics"].copy()
        row["level"] = level_name
        metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)
    logger.info(f"\n{level_name} clustering comparison:")
    logger.info(f"\n{metrics_df.to_string(index=False)}")

    # Save silhouette-by-k curves
    for method_name in ["kmeans", "dtw_kmeans", "hierarchical"]:
        sil_df = results[method_name]["sil_by_k"].copy()
        sil_df["method"] = method_name
        sil_df["level"] = level_name
        sil_df.to_csv(RESULTS_DIR / f"silhouette_{level_name}_{method_name}.csv", index=False)

    # Save linkage matrix and the feature matrix for visualization
    np.save(RESULTS_DIR / f"linkage_{level_name}.npy", results["hierarchical"]["linkage"])
    np.save(RESULTS_DIR / f"feature_matrix_{level_name}.npy", X)
    pd.Series(group_ids).to_csv(RESULTS_DIR / f"feature_ids_{level_name}.csv", index=False)

    return assignments, metrics_df


def main():
    set_seeds()
    logger.info("=" * 60)
    logger.info("Starting temporal clustering pipeline")
    logger.info(f"Dev mode: {DEV_MODE}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load aggregated data
    district_path = DATA_PROCESSED / "weekly_district.parquet"
    section_path = DATA_PROCESSED / "weekly_section.parquet"

    if not district_path.exists() or not section_path.exists():
        logger.error(f"Weekly data not found in {DATA_PROCESSED}. Run aggregate.py first.")
        sys.exit(1)

    df_district = pd.read_parquet(district_path)
    df_section = pd.read_parquet(section_path)
    logger.info(f"Loaded district data: {df_district.shape}")
    logger.info(f"Loaded section data: {df_section.shape}")

    all_metrics = []
    for level, df_level, group_col in [
        ("district", df_district, "District_Code"),
        ("section", df_section, "Section_Code"),
    ]:
        assignments, metrics = cluster_level(df_level, group_col, level)
        if assignments.empty:
            continue
        assignments.to_parquet(RESULTS_DIR / f"cluster_assignments_{level}.parquet", index=False)
        all_metrics.append(metrics)

    if not all_metrics:
        logger.error("No level had enough groups to cluster")
        sys.exit(1)

    pd.concat(all_metrics, ignore_index=True).to_csv(RESULTS_DIR / "cluster_metrics.csv", index=False)
    logger.info(f"\nAll metrics saved to {RESULTS_DIR / 'cluster_metrics.csv'}")
    logger.info("Clustering pipeline complete")


if __name__ == "__main__":
    main()
