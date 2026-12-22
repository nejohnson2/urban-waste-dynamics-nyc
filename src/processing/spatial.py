"""
Spatial data processing pipeline.

Loads DSNY shapefiles, fetches Census population data, performs spatial
joins, and produces enriched GeoDataFrames.

Usage:
    python -m src.processing.spatial
"""

import sys
import warnings

import geopandas as gpd
import pandas as pd

from src.config import (
    CENSUS_ACS_YEAR,
    CENSUS_API_KEY,
    DATA_SPATIAL,
    FREQUENCIES_SHP,
    NYC_COUNTY_FIPS,
    SECTIONS_SHP,
    section_to_district,
    setup_logging,
)

logger = setup_logging("spatial")


def load_dsny_sections() -> gpd.GeoDataFrame:
    """Load and clean DSNY sections shapefile."""
    logger.info(f"Loading sections shapefile: {SECTIONS_SHP}")
    gdf = gpd.read_file(SECTIONS_SHP)
    logger.info(f"  Loaded {len(gdf)} section polygons, CRS: {gdf.crs}")

    # Inspect column names
    logger.info(f"  Columns: {list(gdf.columns)}")

    # Identify the section code column (varies by shapefile version)
    code_col = None
    for candidate in ["Sections", "DSNY_Secti", "Section", "SEC_CODE", "SECTION", "DSECT"]:
        if candidate in gdf.columns:
            code_col = candidate
            break

    if code_col is None:
        # Use the first non-geometry column that looks like a code
        for col in gdf.columns:
            if col != "geometry" and gdf[col].dtype == object:
                code_col = col
                break

    if code_col is None:
        logger.error("Could not identify section code column in shapefile")
        sys.exit(1)

    logger.info(f"  Using '{code_col}' as section identifier")
    gdf = gdf.rename(columns={code_col: "Section_Code"})
    gdf["Section_Code"] = gdf["Section_Code"].astype(str).str.strip()
    gdf["District_Code"] = gdf["Section_Code"].map(section_to_district)
    logger.info(f"  {gdf['District_Code'].nunique()} districts derived from section codes")

    # Reproject to EPSG:4326 for Census compatibility, keep a projected copy
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:2263")  # NY State Plane (common for NYC data)
    gdf_proj = gdf.to_crs("EPSG:2263")  # projected for area calculations
    gdf = gdf.to_crs("EPSG:4326")       # geographic for Census join

    # Store area in sq meters from projected CRS
    gdf["area_sqm"] = gdf_proj.geometry.area

    return gdf


def load_collection_frequencies() -> gpd.GeoDataFrame | None:
    """Load citywide collection frequencies shapefile."""
    if not FREQUENCIES_SHP.exists():
        logger.warning(f"Frequencies shapefile not found: {FREQUENCIES_SHP}")
        return None

    logger.info(f"Loading collection frequencies: {FREQUENCIES_SHP}")
    gdf = gpd.read_file(FREQUENCIES_SHP)
    logger.info(f"  Loaded {len(gdf)} features, columns: {list(gdf.columns)}")
    return gdf


def fetch_census_population() -> gpd.GeoDataFrame | None:
    """
    Fetch tract-level total population (ACS 5-year, table B01001) for the
    five NYC counties from the Census Data API, with tract geometries from
    TIGERweb. Requires network access and a Census API key in the
    CENSUS_API_KEY environment variable (.env); TIGERweb needs no key.

    Returns None if the fetch fails, in which case the population join is
    skipped.
    """
    import requests

    counties = [fips[2:] for fips in NYC_COUNTY_FIPS]  # 36005 -> 005

    if not CENSUS_API_KEY:
        logger.error(
            "CENSUS_API_KEY is not set. The Census Data API rejects requests "
            "without a key. Request a free key at "
            "https://api.census.gov/data/key_signup.html and add "
            "CENSUS_API_KEY=<key> to .env, then re-run `make spatial`."
        )
        return None
    logger.info(f"Fetching ACS {CENSUS_ACS_YEAR} 5-year tract population for NYC...")

    try:
        base_url = f"https://api.census.gov/data/{CENSUS_ACS_YEAR}/acs/acs5"
        tracts_all = []
        for county_fips in counties:
            params = {
                "get": "B01001_001E,NAME",
                "for": "tract:*",
                "in": f"state:36 county:{county_fips}",
                "key": CENSUS_API_KEY,
            }
            resp = requests.get(base_url, params=params, timeout=30, allow_redirects=False)
            if resp.is_redirect or "x-datawebapi-keyerror" in resp.headers:
                raise RuntimeError("Census API rejected CENSUS_API_KEY (missing or invalid key)")
            resp.raise_for_status()
            data = resp.json()
            tracts_all.append(pd.DataFrame(data[1:], columns=data[0]))

        tracts_df = pd.concat(tracts_all, ignore_index=True)
        tracts_df["population"] = pd.to_numeric(
            tracts_df["B01001_001E"], errors="coerce"
        ).fillna(0)
        tracts_df["GEOID"] = tracts_df["state"] + tracts_df["county"] + tracts_df["tract"]

        # 2010-vintage tract boundaries (used by ACS 2010 through 2019)
        tiger_url = (
            "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
            "tigerWMS_ACS2019/MapServer/8/query"
        )
        geom_frames = []
        for county_fips in counties:
            params = {
                "where": f"STATE='36' AND COUNTY='{county_fips}'",
                "outFields": "GEOID,BASENAME",
                "outSR": "4326",
                "f": "geojson",
                "returnGeometry": "true",
            }
            resp = requests.get(tiger_url, params=params, timeout=60)
            resp.raise_for_status()
            geom_frames.append(
                gpd.GeoDataFrame.from_features(resp.json()["features"], crs="EPSG:4326")
            )

        tracts_geo = pd.concat(geom_frames, ignore_index=True)
        tracts_geo = tracts_geo.merge(
            tracts_df[["GEOID", "population"]], on="GEOID", how="left"
        )
        n_unmatched = int(tracts_geo["population"].isna().sum())
        if n_unmatched:
            logger.warning(f"  {n_unmatched} tract geometries have no population record")
        tracts_geo["population"] = tracts_geo["population"].fillna(0)
        logger.info(
            f"  Fetched {len(tracts_geo)} tracts, "
            f"total population {int(tracts_geo['population'].sum()):,}"
        )
        return tracts_geo

    except Exception as e:
        # Never log the request URL here: it contains the API key
        logger.error(f"Census data fetch failed: {type(e).__name__}: {str(e).replace(CENSUS_API_KEY, '***')}")
        logger.info("Proceeding without population data")
        return None


def spatial_join_population(
    sections: gpd.GeoDataFrame, tracts: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """
    Area-weighted interpolation of tract population into DSNY sections.

    A tract's population is split across the sections it overlaps in
    proportion to overlap area. The weights are normalized by the tract's
    total area *inside the section layer*, not its full polygon area: tract
    polygons extend over water and other uncollected land, and dividing by
    the full area would silently discard those residents.
    """
    logger.info("Performing area-weighted population interpolation...")

    # Work in projected CRS for accurate area calculations
    sections_proj = sections.to_crs("EPSG:2263")
    tracts_proj = tracts.to_crs("EPSG:2263")

    # Overlay (intersection)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        overlay = gpd.overlay(
            sections_proj[["Section_Code", "geometry"]],
            tracts_proj[["GEOID", "population", "geometry"]],
            how="intersection",
        )

    overlay["overlap_area"] = overlay.geometry.area
    overlay["covered_area"] = overlay.groupby("GEOID")["overlap_area"].transform("sum")
    overlay["area_fraction"] = overlay["overlap_area"] / overlay["covered_area"]
    overlay["pop_allocated"] = overlay["population"] * overlay["area_fraction"]

    # Sum allocated population per section
    pop_by_section = (
        overlay.groupby("Section_Code")["pop_allocated"]
        .sum()
        .reset_index()
        .rename(columns={"pop_allocated": "population"})
    )
    pop_by_section["population"] = pop_by_section["population"].round(0).astype(int)

    # Merge back
    sections = sections.merge(pop_by_section, on="Section_Code", how="left")
    sections["population"] = sections["population"].fillna(0).astype(int)

    tract_total = int(tracts["population"].sum())
    assigned = int(sections["population"].sum())
    uncovered = tracts.loc[~tracts["GEOID"].isin(overlay["GEOID"]), "population"].sum()
    logger.info(f"  Population assigned to {(sections['population'] > 0).sum()} / {len(sections)} sections")
    logger.info(
        f"  Total population: {assigned:,} of {tract_total:,} in tracts "
        f"({assigned / max(tract_total, 1):.1%}); "
        f"{int(uncovered):,} live in tracts with no section overlap"
    )

    return sections


def main():
    logger.info("=" * 60)
    logger.info("Starting spatial data processing pipeline")

    DATA_SPATIAL.mkdir(parents=True, exist_ok=True)

    # Load shapefiles
    sections = load_dsny_sections()

    frequencies = load_collection_frequencies()
    if frequencies is not None:
        freq_path = DATA_SPATIAL / "collection_frequencies.parquet"
        frequencies.to_parquet(freq_path)
        logger.info(f"Saved collection frequencies to {freq_path}")

    # Save base sections
    base_path = DATA_SPATIAL / "dsny_sections.parquet"
    sections.to_parquet(base_path)
    logger.info(f"Saved base sections to {base_path}")

    # Fetch Census data and join
    tracts = fetch_census_population()
    if tracts is not None:
        sections_pop = spatial_join_population(sections, tracts)
        pop_path = DATA_SPATIAL / "dsny_sections_with_pop.parquet"
        sections_pop.to_parquet(pop_path)
        logger.info(f"Saved sections with population to {pop_path}")
    else:
        logger.warning("Skipping population join — Census data unavailable")
        stale = DATA_SPATIAL / "dsny_sections_with_pop.parquet"
        if stale.exists():
            logger.warning(
                f"{stale.name} from an earlier run is still on disk and was NOT "
                "refreshed; its population values predate this run"
            )

    logger.info("Spatial processing pipeline complete")


if __name__ == "__main__":
    main()
