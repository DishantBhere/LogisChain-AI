from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = BASE_DIR / "data" / "DataCoSupplyChainDataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "supply_chain_clean.csv"


# ============================================================
# COLUMNS TO REMOVE
# ============================================================

# Personal/sensitive information that should not be used
# for machine-learning features.
SENSITIVE_COLUMNS = [
    "Customer Email",
    "Customer Password",
    "Customer Fname",
    "Customer Lname",
    "Customer Street",
    "Customer Zipcode",
]

# Columns that are unavailable or inappropriate for
# prediction because they can leak the delivery outcome.
LEAKAGE_COLUMNS = [
    "Delivery Status",
    "Days for shipping (real)",
    "shipping date (DateOrders)",
    "Order Status",
]

# Columns with no useful information.
UNUSABLE_COLUMNS = [
    "Product Description",
    "Order Zipcode",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_raw_data():
    """Load the original DataCo supply-chain dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(
        RAW_DATA_PATH,
        encoding="latin1"
    )

    return df


# ============================================================
# CLEAN DATA
# ============================================================

def clean_data(df):
    """Clean the raw dataset for downstream processing."""

    df = df.copy()

    original_rows = len(df)
    original_columns = len(df.columns)

    # --------------------------------------------------------
    # Remove duplicate rows
    # --------------------------------------------------------

    df = df.drop_duplicates().reset_index(drop=True)

    # --------------------------------------------------------
    # Remove sensitive columns
    # --------------------------------------------------------

    sensitive_to_remove = [
        col for col in SENSITIVE_COLUMNS
        if col in df.columns
    ]

    df = df.drop(
        columns=sensitive_to_remove,
        errors="ignore"
    )

    # --------------------------------------------------------
    # Remove leakage columns
    # --------------------------------------------------------

    leakage_to_remove = [
        col for col in LEAKAGE_COLUMNS
        if col in df.columns
    ]

    df = df.drop(
        columns=leakage_to_remove,
        errors="ignore"
    )

    # --------------------------------------------------------
    # Remove unusable columns
    # --------------------------------------------------------

    unusable_to_remove = [
        col for col in UNUSABLE_COLUMNS
        if col in df.columns
    ]

    df = df.drop(
        columns=unusable_to_remove,
        errors="ignore"
    )

    # --------------------------------------------------------
    # Convert date columns
    # --------------------------------------------------------

    date_columns = [
        "order date (DateOrders)"
    ]

    for column in date_columns:

        if column in df.columns:

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

    # --------------------------------------------------------
    # Handle remaining missing values
    # --------------------------------------------------------

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    categorical_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in numeric_columns:

        if df[column].isna().any():

            df[column] = df[column].fillna(
                df[column].median()
            )

    for column in categorical_columns:

        if df[column].isna().any():

            mode = df[column].mode()

            if not mode.empty:
                df[column] = df[column].fillna(
                    mode.iloc[0]
                )
            else:
                df[column] = df[column].fillna(
                    "Unknown"
                )

    # --------------------------------------------------------
    # Sort by order date where available
    # --------------------------------------------------------

    if "order date (DateOrders)" in df.columns:

        df = df.sort_values(
            "order date (DateOrders)"
        ).reset_index(drop=True)

    # --------------------------------------------------------
    # Print processing summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("LOGISCHAIN AI - DATA PIPELINE")
    print("=" * 60)

    print(f"\nOriginal rows    : {original_rows:,}")
    print(f"Original columns : {original_columns}")

    print(f"\nProcessed rows    : {len(df):,}")
    print(f"Processed columns : {len(df.columns)}")

    print(
        f"\nRemoved rows     : "
        f"{original_rows - len(df):,}"
    )

    print(
        f"Removed columns  : "
        f"{original_columns - len(df.columns)}"
    )

    print("\nRemaining missing values:")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if missing.empty:
        print("None")
    else:
        print(missing.to_string())

    print("\nTarget distribution:")

    if "Late_delivery_risk" in df.columns:

        print(
            df["Late_delivery_risk"]
            .value_counts()
            .sort_index()
            .to_string()
        )

    print("\nFinal columns:")

    for index, column in enumerate(
        df.columns,
        start=1
    ):
        print(f"{index:02d}. {column}")

    print("\n" + "=" * 60)

    return df


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

def save_processed_data(df):
    """Save cleaned data to the processed-data directory."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    print(
        f"\nProcessed dataset saved to:\n"
        f"{PROCESSED_DATA_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading raw dataset...")

    df = load_raw_data()

    print(
        f"Raw dataset loaded: "
        f"{len(df):,} rows × {len(df.columns)} columns"
    )

    processed_df = clean_data(df)

    save_processed_data(processed_df)

    print("\nData pipeline completed successfully.")

## Created by Dishant Bhere 
if __name__ == "__main__":
    main()