# LogisChain AI System — Logistic Regression Model Card

## 1. Model Overview

**Model Name:** Logistic Regression
**Project:** LogisChain AI System
**Task:** Shipment Late Delivery Risk Prediction
**Model Type:** Binary Classification
**Target Variable:** `Late_delivery_risk`

The model predicts whether a shipment is likely to experience a late delivery.

* `0` → On-time delivery
* `1` → Late delivery

---

## 2. Dataset

**Dataset:** DataCo Smart Supply Chain Dataset

**Total Records:** 180,519

The original dataset contains 53 columns. After preprocessing and feature engineering, the project contains **67 features**, including **26 engineered features**.

### Target Distribution

| Target        | Records | Percentage |
| ------------- | ------: | ---------: |
| On Time (`0`) |  81,542 |     45.17% |
| Late (`1`)    |  98,977 |     54.83% |

---

## 3. Feature Engineering

The feature engineering pipeline produced **26 new features** from the processed dataset.

Examples include:

* `Order_Year`
* `Order_Month`
* `Order_Quarter`
* `Order_DayOfWeek`
* `Is_Weekend`
* `Scheduled_Days_Category`
* `Scheduled_Days_Squared`
* `Revenue_per_Quantity`
* `Price_per_Quantity`
* `Net_Sales_After_Discount`
* `Discount_Impact`
* `Profit_per_Quantity`
* `Profit_Margin`
* `Customer_Sales_Ratio`
* `Item_vs_Product_Price`
* `Item_Product_Price_Ratio`
* `Latitude_Absolute`
* `Longitude_Absolute`
* `Geographic_Magnitude`
* `Items_Per_Order`
* `Customer_Order_Count`
* `Shipping_Discount_Interaction`
* `Quantity_Discount_Interaction`
* `Price_Discount_Interaction`

The final feature dataset contains **67 columns**.

---

## 4. Leakage Prevention

The project explicitly avoids features that could reveal the outcome after the shipment process has occurred.

The following columns were excluded from model inputs when applicable:

* `Delivery Status`
* `Days for shipping (real)`
* `shipping date (DateOrders)`
* `Order Status`

Identifier and high-cardinality fields were also excluded from model training where appropriate.

The target variable `Late_delivery_risk` is used only as the prediction target and is not included as an input feature.

---

## 5. Data Split

The dataset was divided into training and testing sets using a stratified split.

**Training records:** 144,415
**Testing records:** 36,104
**Test size:** 20%
**Random state:** 42

Stratification was used to maintain the target-class distribution across training and testing datasets.

---

## 6. Preprocessing

### Numerical Features

The numerical preprocessing pipeline uses:

1. Median imputation for missing values.
2. Standard scaling.

### Categorical Features

The categorical preprocessing pipeline uses:

1. Most-frequent-value imputation.
2. One-hot encoding.
3. Unknown categories are handled safely.

The preprocessing pipeline is fitted using training data and then applied to the test data.

---

## 7. Model Comparison

Three classification models were evaluated.

| Model                   |   Accuracy |  Precision |     Recall |   F1 Score |    ROC-AUC |
| ----------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| **Logistic Regression** | **0.7119** | **0.7834** | **0.6560** | **0.7141** | **0.7811** |
| Random Forest           |     0.6907 |     0.7958 |     0.5863 |     0.6752 |     0.7559 |
| Decision Tree           |     0.7024 |     0.8465 |     0.5586 |     0.6731 |     0.7511 |

### Model Selection

**Logistic Regression** was selected as the final model because it achieved the strongest overall performance across the evaluated metrics, including the highest ROC-AUC and F1 score among the tested models.

---

## 8. Final Model Performance

The final Logistic Regression model achieved:

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **71.19%** |
| Precision | **78.34%** |
| Recall    | **65.60%** |
| F1 Score  | **71.41%** |
| ROC-AUC   | **0.7811** |

### Interpretation

The ROC-AUC of **0.7811** indicates that the model has useful ability to distinguish between shipments that are likely to be late and shipments that are likely to be on time.

The recall for the late-delivery class is **65.60%**, meaning the model identifies a substantial portion of late shipments, while some late shipments are still missed.

---

## 9. Confusion Matrix

The final model produced the following confusion matrix:

```text
[[12717  3591]
 [ 6809 12987]]
```

Interpretation:

* True negatives: **12,717**
* False positives: **3,591**
* False negatives: **6,809**
* True positives: **12,987**

---

## 10. Risk Prediction

The model produces a probability of late delivery.

The dashboard converts this probability into three risk categories:

* **LOW:** probability < 40%
* **MEDIUM:** probability from 40% to below 70%
* **HIGH:** probability ≥ 70%

These categories are intended as operational risk indicators rather than guarantees of delivery outcomes.

---

## 11. Intended Use

The model is intended to support supply-chain decision making by identifying shipments that may have an increased risk of late delivery.

Potential uses include:

* Shipment monitoring
* Early risk identification
* Operational prioritization
* Supply-chain dashboard analytics
* Supporting logistics planning

The model should be used as a decision-support system rather than as an automatic replacement for operational judgment.

---

## 12. Limitations

The model has several limitations:

1. It is trained using historical supply-chain data.
2. Historical patterns may not represent future operational conditions.
3. Some late shipments are incorrectly predicted as on-time.
4. Model performance may change when the underlying data distribution changes.
5. Predictions should not be interpreted as guaranteed delivery outcomes.
6. External events such as weather, transportation disruptions, strikes, or unexpected supply-chain events may affect actual delivery performance but may not be represented in the available dataset.

---

## 13. Monitoring Considerations

Future versions of the system should monitor:

* Prediction performance
* Class distribution
* Feature distribution
* Data drift
* Prediction probability distribution
* False-negative rate
* Model performance over time

If the underlying supply-chain data changes significantly, the model should be re-evaluated and potentially retrained.

---

## 14. Model Artifacts

The trained model and preprocessing artifacts are stored in the project `models/` directory.

Key artifacts include:

* `logistic_regression_v2.pkl`
* `preprocessor_v2.pkl`

Evaluation reports are stored in the `reports/` directory.

---

## 15. Evaluation Artifacts

The project generates:

* `model_comparison.csv`
* `model_metrics.csv`
* `confusion_matrix.png`
* `roc_curve.png`
* `prediction_distribution.png`

These artifacts provide quantitative and visual evaluation of the final model.

---

## 16. Summary

LogisChain AI System uses machine learning to predict shipment late-delivery risk from supply-chain data.

The final Logistic Regression model was selected after comparison with Decision Tree and Random Forest models. It achieved an accuracy of **71.19%** and ROC-AUC of **0.7811** on the held-out test dataset.

The project includes preprocessing, feature engineering, leakage prevention, model comparison, evaluation, risk prediction, and an interactive dashboard.
