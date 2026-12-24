# Customer Purchasing Decision & Psychological Behavior Engine

[![Streamlit Live Demo](https://shields.io)](https://customer-psych-ml-isktegf8atrjk6azbnjxog.streamlit.app/)
[![FastAPI Swagger Docs](https://shields.io)](https://onrender.com)
[![CI Pipeline](https://github.com)](https://github.com)
![Python 3.11+](https://shields.io)

An end-to-end, explainable Machine Learning system that predicts **90-day repeat purchase decisions** on ~100,000 real Brazilian e-commerce orders (Olist dataset) by modeling **behavioral economics and consumer psychology signals** rather than static demographics.

- **Live Interactive Dashboard:** [customer-psych-ml.streamlit.app](https://customer-psych-ml-isktegf8atrjk6azbnjxog.streamlit.app/)
- **Live FastAPI Backend & Swagger Docs:** [https://onrender.com](https://onrender.com)

---

## Live Interactive Demo & Architecture

> **Note on Cold Starts:** The FastAPI inference service is hosted on Render's free tier and sleeps after 15 minutes of inactivity. If opening the dashboard after an idle period, allow ~30 seconds for the backend container to wake up.

![Dashboard Preview](assets/dashboard_demo.png)

### System Architecture

```text
Raw Olist Tables (5 CSVs)
       │
       ▼
Leakage-Free Temporal Cutoff Pipeline (src/features.py + src/sentiment.py)
  ├─ Historical Window (< T_cutoff) ──► 14 Behavioral & Psychological Features
  └─ Future Window [T_cutoff, +90d)  ──► Binary Target (will_repurchase_90d)
       │
       ▼
Modeling & Explainability Layer (src/train.py)
  ├─ StandardScaler + K-Means (k=4)  ──► Customer Psychological Archetypes
  ├─ Platt-Calibrated LightGBM       ──► Well-Calibrated Repurchase Probabilities
  └─ SHAP TreeExplainer              ──► Per-Customer Log-Odds Push/Pull Drivers
       │
       ▼
Production Serving & Simulation (Docker / Render + Streamlit Cloud)
  ├─ FastAPI (/health, /predict, /simulate)
  └─ Streamlit UI (Live Behavioral Sliders + "What-If" Retention Simulator)
```

---

## Behavioral Economics Feature Engineering

Instead of demographic proxies, this pipeline joins 5 relational Olist tables (`orders`, `customers`, `order_items`, `order_payments`, `order_reviews`) to quantify 6 psychological dimensions of consumer decision-making:

| Psychological Construct | Engineered Features | Behavioral Mechanism |
| :--- | :--- | :--- |
| **Shipping Pain Friction** | `avg_freight_ratio` | High freight-to-item price ratios trigger perceived unfairness and cart/brand abandonment. |
| **Mental Accounting** | `max_installments`, `voucher_usage_rate` | Splitting payments into credit installments reduces immediate payment pain; vouchers signal discount framing. |
| **Expectation Violation** | `avg_delivery_delta_days`, `late_delivery_rate` | Negative delta (early arrival) builds trust; positive delta (late arrival) causes post-purchase regret. |
| **Emotional Valence** | `avg_review_score`, `review_length_mean`, `review_sentiment` | Negation-aware Portuguese lexicon (`não`, `nunca`, `jamais`) blended with star rating valence. |
| **Circadian Impulse** | `late_night_order_ratio`, `weekend_order_ratio` | Late-night orders (10 PM–4 AM) capture lower cognitive inhibition vs. planned weekday shopping. |
| **Habit Lock-In (RFM)** | `recency_days`, `order_count`, `total_spend`, `avg_order_value` | Tracks habit decay and sunk-cost loyalty over time. |

---

## Discovered Psychological Archetypes (K-Means)

Unsupervised clustering (`k=4`, fit strictly on the training window) segments buyers into actionable personas:

1. **Shipping-Sensitive Shoppers:** Disproportionately high freight-to-price ratios; highly responsive to free-shipping thresholds.
2. **Installment Planners:** Rely on multi-month credit card installments to smooth larger basket purchases.
3. **Late-Night Impulse Buyers:** High share of late-night transactions driven by low-friction browsing.
4. **Steady Expectation-Driven Buyers:** Reliable baseline shoppers sensitive to on-time fulfillment.

---

## Out-of-Time Validation Results

To prevent temporal data leakage, features and labels are strictly separated by cutoff timestamps (`2018-02-01` for training on 50,273 customers; `2018-05-01` for out-of-time testing on 70,259 customers, where the base 90-day repeat purchase rate is **0.63%**):

| Metric | Value | Why It Matters |
| :--- | :--- | :--- |
| **PR-AUC (Average Precision)** | **0.0162** (~2.6x random baseline) | Primary ranking metric under severe class imbalance (0.63% positive rate). |
| **ROC-AUC** | **0.5640** | Out-of-time discrimination across unseen future shoppers. |
| **Brier Score** | **0.00622** | Verifies smooth probability calibration via Platt scaling (`CalibratedClassifierCV`). |

---

## Repository Structure

```text
customer-psych-ml/
├── .github/workflows/ci.yml           # Automated Ruff linting & pytest CI
├── app/
│   ├── api.py                         # FastAPI service (/health, /predict, /simulate)
│   └── dashboard.py                   # Streamlit interactive UI & "What-If" simulator
├── artifacts/                         # Exported .joblib models, SHAP explainer & metadata
├── assets/                            # Dashboard & API screenshots for documentation
├── notebooks/
│   └── 01_eda_psych_signals.ipynb     # Exploratory data analysis & behavioral hypothesis charts
├── src/
│   ├── features.py                    # Leakage-free temporal window feature builder
│   ├── sentiment.py                   # Portuguese negation-aware review sentiment scorer
│   └── train.py                       # K-Means + Calibrated LightGBM + SHAP training script
├── tests/
│   └── test_pipeline.py               # End-to-end synthetic Olist & FastAPI test suite
├── Dockerfile                         # Production container image
├── docker-compose.yml                 # Local multi-container orchestration
├── packages.txt                       # Linux system dependency (libgomp1) for LightGBM
└── requirements.txt                   # Python dependencies
```

---

## Run Locally

### 1. Clone & Install
```bash
git clone https://github.com/Ksh2007/customer-psych-ml.git
cd customer-psych-ml
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest httpx
```

### 2. Run Automated Tests
```bash
pytest -v tests/
```

### 3. Train on Olist Data (Optional — Pre-Trained Artifacts Included)
Download the [Olist Brazilian E-Commerce Dataset](https://kaggle.com) into `data/raw/` and run:
```bash
python src/train.py
```

### 4. Start Backend & Dashboard
```bash
# Terminal 1: FastAPI
uvicorn app.api:app --reload --port 8000

# Terminal 2: Streamlit
streamlit run app/dashboard.py
```

---

## Methodological Limitations & Future Work

- **Observational vs. Causal Inference:** The `/simulate` endpoint performs sensitivity analysis on an observational model. Deploying true promotional targeting would require **uplift modeling** (e.g., T-Learner or Causal Forest trained on randomized A/B voucher experiments) to isolate persuadable customers.
- **Cold-Start Feature Coverage:** ~97% of Olist buyers have only 1 historical order, capping out-of-time predictability; enriching with clickstream session dwell time and product category embeddings would capture earlier intent signals.
