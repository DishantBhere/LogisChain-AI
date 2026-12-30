from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "supply_chain_clean.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "features"

OUTPUT_PATH = (
    OUTPUT_DIR
    / "supply_chain_features.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    """Load the cleaned supply-chain dataset."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found:\n{INPUT_PATH}\n\n"
            "Run the data pipeline first."
        )

    return pd.read_csv(INPUT_PATH)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(df):
    """Create derived operational, financial, temporal
    and geographic features.
    """

    df = df.copy()

    # --------------------------------------------------------
    # 1. Temporal features
    # --------------------------------------------------------

    date_column = "order date (DateOrders)"

    if date_column in df.columns:

        df[date_column] = pd.to_datetime(
            df[date_column],
            errors="coerce"
        )

        df["Order_Year"] = (
            df[date_column].dt.year
        )

        df["Order_Month"] = (
            df[date_column].dt.month
        )

        df["Order_Quarter"] = (
            df[date_column].dt.quarter
        )

        df["Order_Day"] = (
            df[date_column].dt.day
        )

        df["Order_DayOfWeek"] = (
            df[date_column].dt.dayofweek
        )

        df["Order_WeekOfYear"] = (
            df[date_column].dt.isocalendar().week
            .astype("int64")
        )

        df["Is_Weekend"] = (
            df["Order_DayOfWeek"] >= 5
        ).astype(int)

    # --------------------------------------------------------
    # 2. Shipping features
    # --------------------------------------------------------

    scheduled_days = "Days for shipment (scheduled)"

    if scheduled_days in df.columns:

        df["Scheduled_Days_Category"] = pd.cut(
            df[scheduled_days],
            bins=[-1, 2, 4, 6, np.inf],
            labels=[
                "Fast",
                "Standard",
                "Extended",
                "Long"
            ]
        )

        df["Scheduled_Days_Squared"] = (
            df[scheduled_days] ** 2
        )

    # --------------------------------------------------------
    # 3. Quantity and sales features
    # --------------------------------------------------------

    quantity = "Order Item Quantity"
    sales = "Sales"
    product_price = "Product Price"

    if quantity in df.columns and sales in df.columns:

        df["Revenue_per_Quantity"] = (
            df[sales]
            / df[quantity].replace(0, np.nan)
        )

    if quantity in df.columns and product_price in df.columns:

        df["Price_per_Quantity"] = (
            df[product_price]
            / df[quantity].replace(0, np.nan)
        )

    # --------------------------------------------------------
    # 4. Financial features
    # --------------------------------------------------------

    discount = "Order Item Discount"
    discount_rate = "Order Item Discount Rate"
    profit = "Order Profit Per Order"
    sales_customer = "Sales per customer"

    if sales in df.columns and discount in df.columns:

        df["Net_Sales_After_Discount"] = (
            df[sales] - df[discount]
        )

    if sales in df.columns and discount_rate in df.columns:

        df["Discount_Impact"] = (
            df[sales] * df[discount_rate]
        )

    if profit in df.columns and quantity in df.columns:

        df["Profit_per_Quantity"] = (
            df[profit]
            / df[quantity].replace(0, np.nan)
        )

    if profit in df.columns and sales in df.columns:

        df["Profit_Margin"] = (
            df[profit]
            / df[sales].replace(0, np.nan)
        )

    if sales_customer in df.columns and sales in df.columns:

        df["Customer_Sales_Ratio"] = (
            df[sales_customer]
            / df[sales].replace(0, np.nan)
        )

    # --------------------------------------------------------
    # 5. Product-price features
    # --------------------------------------------------------

    item_price = "Order Item Product Price"

    if item_price in df.columns and product_price in df.columns:

        df["Item_vs_Product_Price"] = (
            df[item_price] - df[product_price]
        )

        df["Item_Product_Price_Ratio"] = (
            df[item_price]
            / df[product_price].replace(0, np.nan)
        )

    # --------------------------------------------------------
    # 6. Geographic features
    # --------------------------------------------------------

    if "Latitude" in df.columns:

        df["Latitude_Absolute"] = (
            df["Latitude"].abs()
        )

    if "Longitude" in df.columns:

        df["Longitude_Absolute"] = (
            df["Longitude"].abs()
        )

    if "Latitude" in df.columns and "Longitude" in df.columns:

        df["Geographic_Magnitude"] = np.sqrt(
            df["Latitude"] ** 2
            + df["Longitude"] ** 2
        )

    # --------------------------------------------------------
    # 7. Order-volume features
    # --------------------------------------------------------

    if "Order Id" in df.columns:

        order_counts = (
            df.groupby("Order Id")["Order Id"]
            .transform("count")
        )

        df["Items_Per_Order"] = order_counts

    if "Customer Id" in df.columns:

        customer_order_count = (
            df.groupby("Customer Id")["Order Id"]
            .transform("nunique")
        )

        df["Customer_Order_Count"] = (
            customer_order_count
        )

    # --------------------------------------------------------
    # 8. Interaction features
    # --------------------------------------------------------

    if (
        scheduled_days in df.columns
        and discount_rate in df.columns
    ):

        df["Shipping_Discount_Interaction"] = (
            df[scheduled_days]
            * df[discount_rate]
        )

    if (
        quantity in df.columns
        and discount_rate in df.columns
    ):

        df["Quantity_Discount_Interaction"] = (
            df[quantity]
            * df[discount_rate]
        )

    if (
        product_price in df.columns
        and discount_rate in df.columns
    ):

        df["Price_Discount_Interaction"] = (
            df[product_price]
            * df[discount_rate]
        )

    # --------------------------------------------------------
    # 9. Clean infinite values
    # --------------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Fill numerical missing values generated
    # by division operations.

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    for column in numeric_columns:

        if df[column].isna().any():

            df[column] = df[column].fillna(
                df[column].median()
            )

    return df


# ============================================================
# SAVE FEATURES
# ============================================================

def save_features(df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nFeature dataset saved to:\n"
        f"{OUTPUT_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("LOGISCHAIN AI - FEATURE ENGINEERING")
    print("=" * 60)

    print("\nLoading processed dataset...")

    df = load_data()

    original_columns = len(df.columns)

    print(
        f"Input shape: "
        f"{len(df):,} rows × {original_columns} columns"
    )

    print("\nCreating engineered features...")

    feature_df = create_features(df)

    new_columns = len(feature_df.columns) - original_columns

    print(
        f"\nOriginal features : {original_columns}"
    )

    print(
        f"Engineered features: {new_columns}"
    )

    print(
        f"Final features    : {len(feature_df.columns)}"
    )

    print("\nNew features:")

    original_column_set = set(df.columns)

    new_features = [
        column
        for column in feature_df.columns
        if column not in original_column_set
    ]

    for index, feature in enumerate(
        new_features,
        start=1
    ):
        print(f"{index:02d}. {feature}")

    save_features(feature_df)

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":
    main()