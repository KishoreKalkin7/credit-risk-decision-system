# Explainable Credit Risk Decision System

A production-grade Risk Intelligence Platform designed to predict credit default, explain decisions with reason codes, enforce fairness, and detect fraud.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Status](https://img.shields.io/badge/Status-Prototype-green)

## 🚀 Features

*   **Risk Prediction**: XGBoost model trained on behavioral features (AUC ~0.78).
*   **Explainable AI**: SHAP-powered reason codes for every decision (e.g., "High limit utilization increases risk").
*   **Fairness Enforced**: Sensitive attributes (Gender, Education) excluded from decisioning; audited for Disparate Impact.
*   **Decision Engine**: Combines risk probabilities, business policy rules, and fraud checks.
*   **Fraud Detection**: Isolation Forest to flag anomalous spending/behavior patterns.
*   **Monitoring**: PSI (Population Stability Index) tracking for drift detection.
*   **Interactive Dashboard**: Streamlit app for portfolio analysis and individual case review.

## 🛠️ Project Structure

```
credit_risk_system/
├── dashboard/          # Streamlit Reporting App
├── data/               # Raw and Processed Data (ignored in git)
├── models/             # Trained Model Binaries (ignored in git)
├── src/
│   ├── data_loader.py      # Data ingestion
│   ├── features.py         # Behavioral feature engineering
│   ├── models.py           # XGBoost training pipeline
│   ├── explainability.py   # SHAP explainer
│   ├── fairness.py         # Bias & Fairness audit
│   ├── decision_engine.py  # Policy & Rules logic
│   ├── fraud.py            # Anomaly detection
│   ├── monitoring.py       # Drift (PSI) calculation
│   └── main.py             # End-to-end execution pipeline
└── requirements.txt
```

## ⚡ Quick Start

### Prerequisites
*   Python 3.8+
*   pip

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/YOUR_USERNAME/credit-risk-system.git
    cd credit-risk-system
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Data Setup**:
    *   Download the [UCI Credit Card Default Dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients).
    *   Place the `.xls` file in `data/raw/`.

### Run the Pipeline
Train the model, run the decision engine, and audit fairness:
```bash
python src/main.py
```

### Launch Dashboard
View the portfolio and explain decisions:
```bash
streamlit run dashboard/app.py
```

## 📊 Methodology

### Behavioral Features
Instead of raw demographics, we focus on behavior:
*   `repayment_delay_max`: Maximum delay in last 6 months.
*   `utilization_trend`: Is the balance growing or shrinking?
*   `payment_ratio`: How much of the bill is being paid off?

### Fairness & Governance
*   **Gender**: Verified to have negligible disparate impact (AIR > 0.9).
*   **Education**: Bias detected in raw data; attribute excluded from model to prevent direct discrimination.

## 🛡️ License
MIT
