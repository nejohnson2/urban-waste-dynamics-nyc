"""
Raw data cleaning pipeline.

Reads the 2.3GB workcomp_extract.csv in chunks, applies cleaning rules,
filters to primary waste streams (Refuse, Paper, MGP), and outputs a
compact parquet file. With DEV_MODE=1 only a subset of districts is kept
and outputs go to data/dev/.

Usage:
    python -m src.processing.clean
"""

import sys

import pandas as pd
from tqdm import tqdm

from src.config import (
    DATA_PROCESSED,
    DEV_MODE,
    DEV_N_DISTRICTS,
    DROP_SECTIONS,
    PRIMARY_STREAM_CODES,
    PRIMARY_STREAMS,
    RAW_COLUMNS,
    RAW_CSV,
    RAW_DTYPES,
    clean_section_code,
    extract_borough,
    section_to_district,
    setup_logging,
)

logger = setup_logging("clean")

CHUNK_SIZE = 500_000  # rows per chunk — balances memory and speed


def clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning rules to a single chunk."""
    # Strip whitespace from string columns (object on pandas 2, str on pandas 3)
    str_cols = chunk.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        chunk[col] = chunk[col].str.strip()

    # Remove placeholder truck IDs
    chunk = chunk[chunk["Truck_ID"] != "9999999"]

    # Drop rows with missing timestamps
    chunk = chunk.dropna(subset=["Collection_Date"])

    # Parse dates
    chunk["Collection_Date"] = pd.to_datetime(
        chunk["Collection_Date"], errors="coerce"
    )
    chunk = chunk.dropna(subset=["Collection_Date"])

    # Remove non-positive tonnages
    chunk = chunk[chunk["Tons_Collected"] > 0]

    # Filter to primary waste streams
    chunk["Material_Type_Code"] = pd.to_numeric(
        chunk["Material_Type_Code"], errors="coerce"
    )
    chunk = chunk.dropna(subset=["Material_Type_Code"])
    chunk["Material_Type_Code"] = chunk["Material_Type_Code"].astype(int)
    chunk = chunk[chunk["Material_Type_Code"].isin(PRIMARY_STREAM_CODES)]

    # Normalize section codes to shapefile naming and drop non-geographic ones
    chunk = chunk.dropna(subset=["Section_Code"])
    chunk = chunk[chunk["Section_Code"] != ""]
    chunk["Section_Code"] = chunk["Section_Code"].map(clean_section_code)
    chunk = chunk[~chunk["Section_Code"].isin(DROP_SECTIONS)]

    # District is derived from the normalized section code so that district
    # and section labels (and the shapefile) always agree. The raw value is
    # kept for auditing.
    chunk = chunk.rename(columns={"District_Code": "District_Code_Raw"})
    chunk["District_Code"] = chunk["Section_Code"].map(section_to_district)

    # Add derived columns
    chunk["borough"] = chunk["District_Code"].apply(extract_borough)
    chunk["material_name"] = chunk["Material_Type_Code"].map(PRIMARY_STREAMS)
    chunk["year"] = chunk["Collection_Date"].dt.year
    chunk["month"] = chunk["Collection_Date"].dt.month
    chunk["week"] = chunk["Collection_Date"].dt.isocalendar().week.astype(int)
    chunk["day_of_week"] = chunk["Collection_Date"].dt.dayofweek

    return chunk


def main():
    logger.info("=" * 60)
    logger.info("Starting raw data cleaning pipeline")
    logger.info(f"Input: {RAW_CSV}")
    logger.info(f"Dev mode: {DEV_MODE}")

    if not RAW_CSV.exists():
        logger.error(f"Raw CSV not found at {RAW_CSV}")
        sys.exit(1)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED / "waste_clean.parquet"

    # Count total rows for progress bar (fast line count)
    logger.info("Counting rows...")
    total_rows = sum(1 for _ in open(RAW_CSV, "r")) - 1  # subtract header
    logger.info(f"Total rows in CSV: {total_rows:,}")

    # Process in chunks
    chunks = []
    rows_read = 0
    rows_kept = 0

    reader = pd.read_csv(
        RAW_CSV,
        usecols=RAW_COLUMNS,
        dtype={k: v for k, v in RAW_DTYPES.items() if k in RAW_COLUMNS},
        chunksize=CHUNK_SIZE,
        on_bad_lines="skip",
    )

    with tqdm(total=total_rows, desc="Cleaning", unit="rows") as pbar:
        for chunk in reader:
            rows_read += len(chunk)

            cleaned = clean_chunk(chunk)
            rows_kept += len(cleaned)
            chunks.append(cleaned)

            pbar.update(len(chunk))

    logger.info(f"Rows read: {rows_read:,}")
    logger.info(f"Rows kept after cleaning: {rows_kept:,}")
    logger.info(f"Drop rate: {1 - rows_kept / rows_read:.1%}")

    # Combine and save
    logger.info("Concatenating chunks...")
    df = pd.concat(chunks, ignore_index=True)

    # Audit the derived district codes against the raw ones: every derived
    # district should correspond to exactly one raw district code.
    pairs = (
        df.groupby(["District_Code", "District_Code_Raw"], observed=True)
        .size()
        .reset_index(name="rows")
    )
    n_raw_per_derived = pairs.groupby("District_Code")["District_Code_Raw"].nunique()
    ambiguous = n_raw_per_derived[n_raw_per_derived > 1].index
    logger.info(
        f"District audit: {pairs['District_Code'].nunique()} derived districts from "
        f"{pairs['District_Code_Raw'].nunique()} raw district codes; "
        f"{len(ambiguous)} derived districts draw on more than one raw code"
    )
    if len(ambiguous) > 0:
        logger.warning(
            "Raw district codes feeding the same derived district:\n"
            + pairs[pairs["District_Code"].isin(ambiguous)].to_string(index=False)
        )

    if DEV_MODE:
        # Keep every row for an evenly spaced subset of districts, so dev
        # series have true tonnages (row sampling would scale and distort them).
        all_districts = sorted(df["District_Code"].unique())
        step = max(1, len(all_districts) // DEV_N_DISTRICTS)
        keep = all_districts[::step][:DEV_N_DISTRICTS]
        df = df[df["District_Code"].isin(keep)].reset_index(drop=True)
        logger.info(f"DEV_MODE: keeping {len(keep)} districts: {keep} ({len(df):,} rows)")

    # Final dtype optimization
    df["Shift_ID"] = df["Shift_ID"].astype("category")
    df["District_Code"] = df["District_Code"].astype("category")
    df["District_Code_Raw"] = df["District_Code_Raw"].astype("category")
    df["Section_Code"] = df["Section_Code"].astype("category")
    df["borough"] = df["borough"].astype("category")
    df["material_name"] = df["material_name"].astype("category")
    df["Material_Type_Code"] = df["Material_Type_Code"].astype("int16")

    # Sort by date for efficient time-based queries
    df = df.sort_values("Collection_Date").reset_index(drop=True)

    logger.info(f"Final shape: {df.shape}")
    logger.info(f"Date range: {df['Collection_Date'].min()} to {df['Collection_Date'].max()}")
    logger.info(f"Districts: {df['District_Code'].nunique()}")
    logger.info(f"Sections: {df['Section_Code'].nunique()}")
    logger.info(f"Material breakdown:\n{df['material_name'].value_counts().to_string()}")

    # Save
    df.to_parquet(output_path, index=False, engine="pyarrow")
    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Saved to {output_path} ({size_mb:.1f} MB)")
    logger.info("Cleaning pipeline complete")


if __name__ == "__main__":
    main()
