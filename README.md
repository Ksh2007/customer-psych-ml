Customer Purchasing Decision & Psychological Behavior Engine

Streamlit URL = "https://customer-psych-ml-isktegf8atrjk6azbnjxog.streamlit.app/"
Render URL = "https://customer-psych-api.onrender.com"

An end-to-end, explainable Machine Learning system that predicts 90-day repeat purchase decisions on ~100,000 real Brazilian e-commerce orders (Olist dataset) by modeling behavioral economics and consumer psychology signals rather than static demographics.

Live Interactive Demo & Architecture

Note on Cold Starts: The FastAPI inference service is hosted on Render's free tier and sleeps after 15 minutes of inactivity. If opening the dashboard after an idle period, allow ~30 seconds for the backend container to wake up.

System Architecture

Show Code
Download diagram SVG

Behavioral Economics Feature Engineering

Instead of demographic proxies, this pipeline joins 5 relational Olist tables (orders, customers, order_items, order_payments, order_reviews) to quantify 6 psychological dimensions of consumer decision-making:

Psychological Construct	Engineered Features	Behavioral Mechanism
Shipping Pain Friction
	avg_freight_ratio	High freight-to-item price ratios trigger perceived unfairness and cart/brand abandonment.
Mental Accounting
	max_installments, voucher_usage_rate	Splitting payments into credit installments reduces immediate payment pain; vouchers signal discount framing.
Expectation Violation
	avg_delivery_delta_days, late_delivery_rate	Negative delta (early arrival) builds trust; positive delta (late arrival) causes post-purchase regret.
Emotional Valence
	avg_review_score, review_length_mean, review_sentiment	Negation-aware Portuguese lexicon (não, nunca, jamais) blended with star rating valence.
Circadian Impulse
	late_night_order_ratio, weekend_order_ratio	Late-night orders (10 PM–4 AM) capture lower cognitive inhibition vs. planned weekday shopping.
Habit Lock-In (RFM)
	recency_days, order_count, total_spend, avg_order_value	Tracks habit decay and sunk-cost loyalty over time.

Behavioral Economics Feature EngineeringExport to Sheets

Discovered Psychological Archetypes (K-Means)

Unsupervised clustering (k=4, fit strictly on the training window) segments buyers into actionable personas:
1. Shipping-Sensitive Shoppers: Disproportionately high freight-to-price ratios; highly responsive to free-shipping thresholds.
2. Installment Planners: Rely on multi-month credit card installments to smooth larger basket purchases.
3. Late-Night Impulse Buyers: High share of late-night transactions driven by low-friction browsing.
4. Steady Expectation-Driven Buyers: Reliable baseline shoppers sensitive to on-time fulfillment.

Out-of-Time Validation Results

To prevent temporal data leakage, features and labels are strictly separated by cutoff timestamps (2018-02-01 for training on 50,273 customers; 2018-05-01 for out-of-time testing on 70,259 customers, where the base 90-day repeat purchase rate is 0.63%):

Metric	Value	Why It Matters
PR-AUC (Average Precision)
	0.0162 (~2.6x random baseline)	Primary ranking metric under severe class imbalance (0.63% positive rate).
ROC-AUC
	0.5640	Out-of-time discrimination across unseen future shoppers.
Brier Score
	0.00622	Verifies smooth probability calibration via Platt scaling (CalibratedClassifierCV).

Out-of-Time Validation ResultsExport to Sheets

Repository Structure

Show Code
Download diagram SVG

Run Locally


1. Clone & Install

bash
git clone https://github.com/Ksh2007/customer-psych-ml.git
cd customer-psych-ml
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest httpx
Use code with caution.

2. Run Automated Tests

bash
pytest -v tests/
Use code with caution.

3. Train on Olist Data (Optional — Pre-Trained Artifacts Included)

Download the Olist Brazilian E-Commerce Dataset into data/raw/ and run:
bash
python src/train.py
Use code with caution.

4. Start Backend & Dashboard

bash
# Terminal 1: FastAPI
uvicorn app.api:app --reload --port 8000

# Terminal 2: Streamlit
streamlit run app/dashboard.py
Use code with caution.

Methodological Limitations & Future Work

• Observational vs. Causal Inference: The /simulate endpoint performs sensitivity analysis on an observational model. Deploying true promotional targeting would require uplift modeling (e.g., T-Learner or Causal Forest trained on randomized A/B voucher experiments) to isolate persuadable customers.
• Cold-Start Feature Coverage: ~97% of Olist buyers have only 1 historical order, capping out-of-time predictability; enriching with clickstream session dwell time and product category embeddings would capture earlier intent signals.
