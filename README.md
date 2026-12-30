<div align="center">

# 🐬 LogisChain AI System 

### AI-Powered Supply Chain Risk Intelligence & Financial Decision System

*Connecting **operational shipment risk** with **financial exposure, trade-finance risk, expected loss and decision-making**.*

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GNN%20%7C%20TCN%20%7C%20Transformer-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-1E8CBE?style=for-the-badge)
![pandas](https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)

<br>

[Overview](#-overview) •
[Dashboard](#-dashboard) •
[Results](#-results) •
[How it works](#-how-it-works) •
[Quick start](#-quick-start) •
[Project structure](#-project-structure)

</div>

---

## ✨ Overview

A late shipment is never only a logistics problem, it is a **financial** one. LogisChain AI predicts which shipments are likely to arrive late, then translates that risk into **revenue at risk, probability of default, expected loss and a recommended financial decision**.

It is built on the **DataCo Smart Supply Chain** dataset (**180,519** orders) and ships with a polished, animated **Streamlit dashboard**.

| | |
|---|---|
| 🚦 **Shipment risk** | Predicts the probability of late delivery and grades it **LOW / MEDIUM / HIGH** |
| 💰 **Financial risk** | Shows how much revenue and profit is tied up in delayed shipments |
| 💳 **Trade-finance risk** | Estimates probability of default, exposure and **expected loss** per shipment |
| 🧠 **Model lab** | Compares classical ML, boosting, graph, sequence and transformer models |
| 🛡️ **Leakage-safe** | Post-delivery columns are removed before training |

---

## 🖥️ Dashboard

The Streamlit app has three tabs:

| Tab | What you get |
|---|---|
| **🚚 Shipment Risk** | Enter shipment, product and financial details and get the late-delivery probability, the predicted outcome, the risk level and a risk gauge |
| **💰 Financial Risk** | Total revenue and profit, delayed-shipment revenue and profit, exposure percentages and revenue at risk by risk level |
| **💳 Trade Finance Risk** | Exposure, expected loss, average PD, risk-grade and financial-decision distributions, and a shipment-level results table |

<div align="center">

<img src="Screenshots/dishS1.png" alt="Trade finance risk overview" width="92%">

<br><br>

<img src="Screenshots/dishS2.png" alt="Risk grade distribution" width="46%">&nbsp;
<img src="Screenshots/dishS3.png" alt="Financial decision distribution" width="46%">

<br><br>

<img src="Screenshots/dishS4.png" alt="Shipment-level trade finance results" width="92%">

</div>

---

## 📊 Results

### 🚚 Late-delivery prediction

Final model: **Logistic Regression**, trained on a stratified 80/20 split (144,415 train / 36,104 test, `random_state=42`).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** ⭐ | **0.7119** | 0.7834 | **0.6560** | **0.7141** | 0.7811 |
| Random Forest | 0.6907 | 0.7958 | 0.5863 | 0.6752 | 0.7559 |
| Decision Tree | 0.7024 | 0.8465 | 0.5586 | 0.6731 | 0.7511 |
| XGBoost | 0.7060 | 0.8458 | 0.5671 | 0.6790 | 0.7828 |
| Improved GCN | 0.6858 | 0.7669 | 0.6486 | 0.7028 | 0.7348 |
| Transformer V2 | 0.6453 | 0.7664 | 0.5053 | 0.6090 | 0.6863 |
| GCN (baseline) | 0.5745 | 0.5755 | 0.9800 | 0.7252 | 0.5652 |

Confusion matrix of the final model on the test set: **12,717** true negatives, **3,591** false positives, **6,809** false negatives and **12,987** true positives.

> The graph models use **4,260 nodes** and **19,506 edges**. Full details are in the [model card](docs/model_cards/logistic_regression_model_card.md).

### 💰 Financial exposure

| Metric | Value |
|---|---:|
| Total revenue | $36,784,735 |
| Revenue on delayed shipments | $20,126,395 (**54.71%**) |
| Total profit | $3,966,903 |
| Profit on delayed shipments | $2,140,052 (**53.95%**) |

### 💳 Trade-finance risk

| Metric | Value |
|---|---:|
| Test shipments | 36,104 |
| Total exposure | $6,626,087 |
| **Expected loss** | **$829,696** |
| Expected loss rate | 12.52% |
| Average probability of default | 23.93% |
| Higher-risk shipments | 8,585 (23.78%) |
| LGD assumption | 45% |

Risk grades across the test shipments: **Low 23,825**, **Very High 6,296**, **Medium 3,694**, **High 2,289**.

### 🔬 Extra models

| Model | Task | Result |
|---|---|---|
| **SC-PD** vs financial-only baseline | Default-risk prediction | ROC-AUC **0.9257** vs 0.9187 |
| **TCN** | Forecasting | MAPE **8.24%** (30 days), **11.59%** (60 days), 17.65% (90 days) |
| **Random Forest** | Cash-conversion-cycle prediction | R² **0.9461**, MAE 60.13, RMSE 124.46 |

---

## 🧠 How it works

```mermaid
flowchart LR
    A[DataCo dataset<br/>180,519 orders] --> B[Data pipeline<br/>clean + remove leakage]
    B --> C[Feature engineering<br/>26 new features]
    C --> D[Model training<br/>and comparison]
    D --> E[Late-delivery<br/>probability]
    E --> F[Financial risk<br/>revenue and profit at risk]
    E --> G[Trade-finance risk<br/>PD, exposure, expected loss]
    F --> H[Streamlit dashboard]
    G --> H
```

### Data and leakage prevention

- Personal fields (email, password, names, street, zip code) are dropped.
- Outcome-revealing columns are excluded: `Delivery Status`, `Days for shipping (real)`, `shipping date (DateOrders)`, `Order Status`.
- The target `Late_delivery_risk` is never used as an input.

### Feature engineering

The 53 original columns become **67 columns** with **26 engineered features**, including:

- **Time:** order year, month, quarter, day, day of week, week of year, weekend flag
- **Shipping:** scheduled-days category and squared scheduled days
- **Money:** revenue per quantity, net sales after discount, discount impact, profit margin, profit per quantity
- **Price and geography:** item-vs-product price, price ratio, absolute latitude and longitude, geographic magnitude
- **Interactions:** shipping × discount, quantity × discount, price × discount

### Risk levels and decisions

| Late-delivery probability | Level |
|---|---|
| below 40% | 🟢 **LOW** |
| 40% to below 70% | 🟡 **MEDIUM** |
| 70% and above | 🔴 **HIGH** |

Trade-finance decisions: **Approve**, **Approve with monitoring**, **Enhanced review** and **High risk, manual review**, each with a recommended action.

```text
Expected Loss = Probability of Default × Exposure at Default × LGD
```

---

## 🚀 Quick start

### 1. Clone and install

```bash
git clone https://github.com/DishantBhere/LogisChain-AI.git
cd LogisChain-AI

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

The graph, TCN and transformer models also need `torch`, and the XGBoost model needs `xgboost`:

```bash
pip install torch xgboost
```

### 2. Run the dashboard

The trained models and report files are already in the repository, so you can launch the app straight away:

```bash
streamlit run dashboard/app.py
```

### 3. Rebuild everything from the raw data (optional)

The dataset is not stored in the repository. Download the **DataCo Smart Supply Chain** dataset and place it here:

```text
data/DataCoSupplyChainDataset.csv
```

Then run the pipeline in order:

```bash
python src/data/data_pipeline.py            # clean data, remove leakage
python src/features/feature_engineering.py  # create the 26 engineered features
python src/models/train_model.py            # train the logistic regression model
python src/models/model_comparison.py       # compare LR, Random Forest, Decision Tree
python src/models/evaluate_model.py         # evaluate the final model
```

### 4. Summarise your own predictions (optional)

```bash
python src/shipment_risk_summary.py predictions.csv --threshold 0.65
```

The CSV needs the columns `shipment_id` and `late_delivery_probability`.

---

## 📁 Project structure

```text
LogisChain-AI/
├── dashboard/
│   └── app.py                      # Streamlit dashboard (3 tabs)
├── src/
│   ├── data/data_pipeline.py       # cleaning and leakage removal
│   ├── features/
│   │   ├── feature_engineering.py  # 26 engineered features
│   │   └── feature_catalog.py      # feature documentation
│   ├── models/
│   │   ├── train_model.py          # logistic regression training
│   │   ├── model_comparison.py     # LR vs RF vs Decision Tree
│   │   ├── evaluate_model.py       # evaluation and metrics
│   │   └── tcn.py                  # temporal convolutional network
│   └── shipment_risk_summary.py    # CLI risk report from predictions
├── models/                         # trained models and preprocessors
├── reports/                        # metrics, comparisons, risk summaries (CSV)
├── docs/model_cards/               # logistic regression model card
├── Screenshots/                    # dashboard screenshots
└── requirements.txt
```

---

## ⚠️ Limitations

- Models learn from **historical** data, so changes in operations or demand can reduce accuracy.
- Some late shipments are missed (recall 65.6% for the final model).
- External events such as weather, strikes or port disruptions are not in the dataset.
- The trade-finance numbers use a **fixed 45% LGD** assumption and a proxy default label.
- Treat predictions as **decision support**, not guaranteed outcomes.

---

## 🧰 Tech stack

**Python** · **pandas** · **NumPy** · **scikit-learn** · **XGBoost** · **PyTorch** · **Streamlit** · **Altair** · **joblib**

---


<div align="center">

<sub>If this project helped you, consider giving it a ⭐</sub>

</div>
