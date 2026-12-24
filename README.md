# Customer Purchasing Decision & Psychological Behavior Engine

An end-to-end machine learning and explainability system that predicts **90-day customer repeat purchasing decisions** by translating raw e-commerce transactions into **behavioral economics and psychological proxies**—served via **FastAPI** and an interactive **Streamlit** decision simulator.

---

## 1. Core Thesis: Modeling *Why* Customers Buy
Using ~100,000 real multi-table orders from the **Olist Brazilian E-Commerce Dataset**, this project engineers behavioral proxies grounded in consumer psychology to capture the friction, trust, and framing mechanisms behind repeat purchases:

| Behavioral / Psychological Construct | Engineered Feature(s) | Underlying Behavioral Mechanism |
| :--- | :--- | :--- |
| **Shipping Pain & Price Friction** | `avg_freight_ratio` (`freight / price`) | High relative shipping fees trigger perceived unfairness and brand abandonment. |
| **Mental Accounting & Credit Framing** | `max_installments`, `voucher_usage_rate` | Splitting payments reduces immediate payment pain; vouchers act as reward triggers. |
| **Expectation Violation & Trust Erosion** | `avg_delivery_delta_days`, `late_delivery_rate` | Early delivery builds trust; late deliveries create post-purchase regret. |
| **Emotional Valence & Effort** | `avg_review_score`, `review_length_mean`, `review_sentiment` | Captures satisfaction memory, review effort, and Portuguese sentiment valence. |
| **Circadian Impulse & Leisure** | `late_night_order_ratio`, `weekend_order_ratio` | Distinguishes late-night buying (10 PM–4 AM) from planned weekday orders. |
| **Habit Lock-In & Decay** | `recency_days`, `order_count`, `total_spend` | Baseline behavioral reinforcement and time-decay dynamics. |

---

## 2. Quickstart

### Local Setup
```bash
pip install -r requirements.txt
# Place Kaggle Olist CSVs inside data/raw/
python src/train.py
uvicorn app.api:app --reload --port 8000
streamlit run app/dashboard.py
```

### Run with Docker Compose
```bash
python src/train.py
docker compose up --build
```
- **Streamlit Dashboard:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`

### Run Automated Tests
```bash
pip install pytest httpx
pytest -v tests/
```
