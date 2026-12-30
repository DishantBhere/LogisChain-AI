from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "features"
    / "supply_chain_features.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "logistic_regression_v2.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor_v2.pkl"


# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "Late_delivery_risk"

TEST_SIZE = 0.20

RANDOM_STATE = 42


# ============================================================
# LEAKAGE / IRRELEVANT COLUMNS
# ============================================================

# These columns should not be used as model inputs.

DROP_COLUMNS = [
    # Target
    "Late_delivery_risk",

    # Leakage-related
    "Delivery Status",
    "Days for shipping (real)",
    "shipping date (DateOrders)",
    "Order Status",

    # High-cardinality / identifier fields
    "Customer Email",
    "Customer Fname",
    "Customer Lname",
    "Customer Password",
    "Customer Street",
    "Product Image",

    "Customer Id",
    "Order Customer Id",
    "Order Id",
    "Order Item Id",
    "Order Item Cardprod Id",
    "Product Card Id",

    # Raw date is replaced by engineered temporal features
    "order date (DateOrders)",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found:\n{DATA_PATH}\n\n"
            "Run feature_engineering.py first."
        )

    df = pd.read_csv(DATA_PATH)

    return df


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(df):

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found."
        )

    # Make sure we only drop columns that actually exist.
    columns_to_drop = [
        column
        for column in DROP_COLUMNS
        if column in df.columns
    ]

    X = df.drop(
        columns=columns_to_drop
    )

    y = df[TARGET]

    return X, y, columns_to_drop


# ============================================================
# BUILD PREPROCESSOR
# ============================================================

def build_preprocessor(X):

    numerical_columns = (
        X.select_dtypes(
            include=["number"]
        ).columns.tolist()
    )

    categorical_columns = (
        X.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()
    )

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ],
        remainder="drop",
    )

    return preprocessor, numerical_columns, categorical_columns


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("=" * 70)
    print("LOGISCHAIN AI - MODEL TRAINING")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print("\nLoading feature dataset...")

    df = load_dataset()

    print(
        f"Dataset shape: "
        f"{df.shape[0]:,} rows × {df.shape[1]} columns"
    )

    # --------------------------------------------------------
    # Prepare
    # --------------------------------------------------------

    print("\nPreparing model data...")

    X, y, dropped_columns = prepare_data(df)

    print(
        f"Input features before filtering: "
        f"{df.shape[1] - 1}"
    )

    print(
        f"Columns removed: "
        f"{len(dropped_columns)}"
    )

    print(
        f"Final model columns: "
        f"{X.shape[1]}"
    )

    print("\nRemoved columns:")

    for column in dropped_columns:
        print(f" - {column}")

    # --------------------------------------------------------
    # Target distribution
    # --------------------------------------------------------

    print("\nTarget distribution:")

    print(
        y.value_counts()
        .sort_index()
        .to_string()
    )

    print("\nTarget percentage:")

    print(
        (
            y.value_counts(
                normalize=True
            )
            .sort_index()
            .mul(100)
            .round(2)
            .astype(str)
            + "%"
        ).to_string()
    )

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

    print("\nCreating stratified train/test split...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(
        f"Training rows: {len(X_train):,}"
    )

    print(
        f"Testing rows : {len(X_test):,}"
    )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------

    print("\nBuilding preprocessing pipeline...")

    (
        preprocessor,
        numerical_columns,
        categorical_columns,
    ) = build_preprocessor(X_train)

    print(
        f"Numerical columns   : "
        f"{len(numerical_columns)}"
    )

    print(
        f"Categorical columns : "
        f"{len(categorical_columns)}"
    )

    # --------------------------------------------------------
    # Fit preprocessing ONLY on training data
    # --------------------------------------------------------

    print(
        "\nFitting preprocessor on training data..."
    )

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print(
        f"Processed training shape: "
        f"{X_train_processed.shape}"
    )

    print(
        f"Processed testing shape : "
        f"{X_test_processed.shape}"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\nTraining Logistic Regression...")

    model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    model.fit(
        X_train_processed,
        y_train,
    )

    print(
        "Model training completed."
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print("\nEvaluating model...")

    y_pred = model.predict(
        X_test_processed
    )

    y_probability = model.predict_proba(
        X_test_processed
    )[:, 1]

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability,
    )

    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE")
    print("=" * 70)

    print(
        f"\nAccuracy : {accuracy:.4f}"
    )

    print(
        f"ROC-AUC  : {roc_auc:.4f}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            digits=4,
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            y_pred,
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_PATH,
    )

    joblib.dump(
        preprocessor,
        PREPROCESSOR_PATH,
    )

    print("\nSaved model:")
    print(MODEL_PATH)

    print("\nSaved preprocessor:")
    print(PREPROCESSOR_PATH)

    print(
        "\nModel training pipeline completed successfully."
    )


if __name__ == "__main__":
    main()