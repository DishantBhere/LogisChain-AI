from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
)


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

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "logistic_regression_v2.pkl"
)

PREPROCESSOR_PATH = (
    BASE_DIR
    / "models"
    / "preprocessor_v2.pkl"
)

REPORT_DIR = BASE_DIR / "reports"

METRICS_PATH = (
    REPORT_DIR
    / "model_metrics.csv"
)

CONFUSION_PATH = (
    REPORT_DIR
    / "confusion_matrix.png"
)

ROC_PATH = (
    REPORT_DIR
    / "roc_curve.png"
)

DISTRIBUTION_PATH = (
    REPORT_DIR
    / "prediction_distribution.png"
)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "Late_delivery_risk"

TEST_SIZE = 0.20

RANDOM_STATE = 42


# ============================================================
# SAME COLUMNS USED DURING TRAINING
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
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("LOGISCHAIN AI - FINAL MODEL EVALUATION")
    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\nLoading feature dataset...")

    df = pd.read_csv(
        DATA_PATH
    )

    columns_to_drop = [
        column
        for column in DROP_COLUMNS
        if column in df.columns
    ]

    X = df.drop(
        columns=columns_to_drop
    )

    y = df[TARGET]

    # --------------------------------------------------------
    # Recreate exact test split
    # --------------------------------------------------------

    print(
        "\nRecreating the original stratified test split..."
    )

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # --------------------------------------------------------
    # Load model and preprocessor
    # --------------------------------------------------------

    print(
        "\nLoading trained model and preprocessor..."
    )

    model = joblib.load(
        MODEL_PATH
    )

    preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    # --------------------------------------------------------
    # Transform test data
    # --------------------------------------------------------

    print(
        "\nTransforming test data..."
    )

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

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

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
    )

    precision = report["1"]["precision"]
    recall = report["1"]["recall"]
    f1 = report["1"]["f1-score"]

    print("\n" + "=" * 70)
    print("FINAL MODEL PERFORMANCE")
    print("=" * 70)

    print(
        f"\nAccuracy : {accuracy:.4f}"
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

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics_df = pd.DataFrame([
        {
            "Model": "Logistic Regression",
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(roc_auc, 4),
            "Test_Rows": len(y_test),
        }
    ])

    metrics_df.to_csv(
        METRICS_PATH,
        index=False,
    )

    print(
        f"\nMetrics saved to:\n{METRICS_PATH}"
    )

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    print(
        "\nCreating confusion matrix..."
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
    )

    print("\nConfusion Matrix:")
    print(cm)

    fig, ax = plt.subplots()

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "On Time",
            "Late",
        ],
    )

    display.plot(
        ax=ax
    )

    ax.set_title(
        "LogisChain AI System - Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        CONFUSION_PATH,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved:\n{CONFUSION_PATH}"
    )

    # --------------------------------------------------------
    # ROC Curve
    # --------------------------------------------------------

    print(
        "\nCreating ROC curve..."
    )

    fig, ax = plt.subplots()

    RocCurveDisplay.from_predictions(
        y_test,
        y_probability,
        ax=ax,
    )

    ax.set_title(
        "LogisChain AI System - ROC Curve"
    )

    fig.tight_layout()

    fig.savefig(
        ROC_PATH,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved:\n{ROC_PATH}"
    )

    # --------------------------------------------------------
    # Prediction Distribution
    # --------------------------------------------------------

    print(
        "\nCreating prediction distribution..."
    )

    fig, ax = plt.subplots()

    ax.hist(
        y_probability[y_test.to_numpy() == 0],
        bins=30,
        alpha=0.6,
        label="Actual On Time",
    )

    ax.hist(
        y_probability[y_test.to_numpy() == 1],
        bins=30,
        alpha=0.6,
        label="Actual Late",
    )

    ax.set_title(
        "LogisChain AI System - Prediction Probability Distribution"
    )

    ax.set_xlabel(
        "Predicted Probability of Late Delivery"
    )

    ax.set_ylabel(
        "Number of Shipments"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        DISTRIBUTION_PATH,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved:\n{DISTRIBUTION_PATH}"
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print(
        "FINAL MODEL EVALUATION COMPLETED SUCCESSFULLY."
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
