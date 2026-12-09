from pathlib import Path
import time

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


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

RESULT_PATH = (
    BASE_DIR
    / "reports"
    / "model_comparison.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "Late_delivery_risk"

RANDOM_STATE = 42

TEST_SIZE = 0.20


# ============================================================
# COLUMNS TO REMOVE
# ============================================================

DROP_COLUMNS = [
    "Late_delivery_risk",
    "Delivery Status",
    "Days for shipping (real)",
    "shipping date (DateOrders)",
    "Order Status",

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

    "order date (DateOrders)",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


# ============================================================
# PREPROCESSOR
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
        ]
    )

    return preprocessor


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("LOGISCHAIN AI - MODEL COMPARISON")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print("\nLoading feature dataset...")

    df = load_data()

    print(
        f"Dataset: "
        f"{len(df):,} rows × {len(df.columns)} columns"
    )

    # --------------------------------------------------------
    # Prepare X / y
    # --------------------------------------------------------

    columns_to_drop = [
        column
        for column in DROP_COLUMNS
        if column in df.columns
    ]

    X = df.drop(
        columns=columns_to_drop
    )

    y = df[TARGET]

    print(
        f"Model input columns: {X.shape[1]}"
    )

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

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
        f"Testing rows: {len(X_test):,}"
    )

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                max_depth=12,
                min_samples_leaf=10,
                random_state=RANDOM_STATE,
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=150,
                max_depth=15,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
    }

    results = []

    # --------------------------------------------------------
    # Train / evaluate
    # --------------------------------------------------------

    for model_name, model in models.items():

        print("\n" + "-" * 70)
        print(f"Training: {model_name}")
        print("-" * 70)

        start_time = time.time()

        preprocessor = build_preprocessor(
            X_train
        )

        X_train_processed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        X_test_processed = (
            preprocessor.transform(
                X_test
            )
        )

        model.fit(
            X_train_processed,
            y_train,
        )

        y_pred = model.predict(
            X_test_processed
        )

        y_probability = model.predict_proba(
            X_test_processed
        )[:, 1]

        elapsed = time.time() - start_time

        accuracy = accuracy_score(
            y_test,
            y_pred,
        )

        precision = precision_score(
            y_test,
            y_pred,
        )

        recall = recall_score(
            y_test,
            y_pred,
        )

        f1 = f1_score(
            y_test,
            y_pred,
        )

        roc_auc = roc_auc_score(
            y_test,
            y_probability,
        )

        results.append({

            "Model": model_name,

            "Accuracy": round(
                accuracy,
                4
            ),

            "Precision": round(
                precision,
                4
            ),

            "Recall": round(
                recall,
                4
            ),

            "F1_Score": round(
                f1,
                4
            ),

            "ROC_AUC": round(
                roc_auc,
                4
            ),

            "Training_Time_Seconds":
                round(
                    elapsed,
                    2
                ),
        })

        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall   : {recall:.4f}"
        )

        print(
            f"F1 Score : {f1:.4f}"
        )

        print(
            f"ROC-AUC  : {roc_auc:.4f}"
        )

        print(
            f"Time     : {elapsed:.2f} seconds"
        )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        by="ROC_AUC",
        ascending=False,
    )

    print("\n" + "=" * 70)
    print("MODEL COMPARISON RESULTS")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        RESULT_PATH,
        index=False,
    )

    print(
        f"\nResults saved to:\n{RESULT_PATH}"
    )

    print(
        "\nModel comparison completed successfully."
    )


if __name__ == "__main__":
    main()