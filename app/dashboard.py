import os

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Customer Purchase & Psychology Lab",
    layout="wide",
)

st.title("Customer Purchasing Decision & Psychological Behavior Engine")
st.caption(
    "Predicts 90-day repeat purchase probability from behavioral & psychological proxies "
    "(shipping friction, mental accounting, delivery expectation gaps, and circadian impulse)."
)

st.sidebar.header("1. Customer Behavioral Profile")

recency_days = st.sidebar.slider("Recency (days since last order)", 1, 250, 25)
order_count = st.sidebar.slider("Past Order Count", 1, 10, 1)
avg_order_value = st.sidebar.slider("Average Basket Value ($)", 20, 800, 140)
total_spend = float(order_count * avg_order_value)

st.sidebar.subheader("Psychological Friction & Framing")
avg_freight_ratio = st.sidebar.slider(
    "Shipping Pain Ratio (Freight / Price)", 0.0, 1.0, 0.18, 0.02
)
max_installments = st.sidebar.slider("Max Payment Installments", 1, 12, 3)
voucher_usage_rate = st.sidebar.slider("Promo / Voucher Usage Rate", 0.0, 1.0, 0.0, 0.1)

st.sidebar.subheader("Trust & Post-Purchase Emotion")
avg_delivery_delta_days = st.sidebar.slider(
    "Delivery Gap vs. Estimate (days, negative = early)", -30, 30, -7
)
late_delivery_rate = 1.0 if avg_delivery_delta_days > 0 else 0.0
avg_review_score = st.sidebar.slider("Average Review Score (1–5)", 1.0, 5.0, 4.5, 0.5)
review_length_mean = st.sidebar.slider("Review Comment Length (chars)", 0, 400, 45)
review_sentiment = st.sidebar.slider(
    "Review Text Sentiment (-1 Negative to +1 Positive)", -1.0, 1.0, 0.5, 0.1
)

st.sidebar.subheader("Impulse & Timing")
late_night_order_ratio = st.sidebar.slider("Late-Night Order Ratio (10PM–4AM)", 0.0, 1.0, 0.1, 0.1)
weekend_order_ratio = st.sidebar.slider("Weekend Order Ratio", 0.0, 1.0, 0.3, 0.1)

baseline_payload = {
    "recency_days": float(recency_days),
    "order_count": int(order_count),
    "total_spend": float(total_spend),
    "avg_order_value": float(avg_order_value),
    "avg_freight_ratio": float(avg_freight_ratio),
    "max_installments": float(max_installments),
    "voucher_usage_rate": float(voucher_usage_rate),
    "avg_delivery_delta_days": float(avg_delivery_delta_days),
    "late_delivery_rate": float(late_delivery_rate),
    "avg_review_score": float(avg_review_score),
    "review_length_mean": float(review_length_mean),
    "review_sentiment": float(review_sentiment),
    "late_night_order_ratio": float(late_night_order_ratio),
    "weekend_order_ratio": float(weekend_order_ratio),
}

try:
    resp = requests.post(f"{API_URL}/predict", json=baseline_payload, timeout=5)
    resp.raise_for_status()
    result = resp.json()
except requests.RequestException as err:
    st.error(
        f"Cannot connect to FastAPI backend at {API_URL}. "
        f"Start it with: `uvicorn app.api:app --reload`\n\nDetails: {err}"
    )
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric(
    "90-Day Repurchase Probability",
    f"{result['repurchase_percentage']:.2f}%",
)
col2.metric(
    "Assigned Psychological Archetype",
    result["psych_archetype"],
)
top_driver = result["top_drivers"][0]
col3.metric(
    "Primary Psychological Driver",
    top_driver["construct"],
    delta=f"SHAP {top_driver['shap_impact']:+.3f}",
)

st.divider()

left_col, right_col = st.columns([1.15, 1.0])

with left_col:
    st.subheader("Why Did They Decide This Way? (SHAP Psychological Drivers)")
    drivers_df = pd.DataFrame(result["top_drivers"])

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in drivers_df["shap_impact"]]
    y_labels = [
        f"{row['construct']}\n({row['feature']}={row['value']})"
        for _, row in drivers_df.iterrows()
    ]
    ax.barh(y_labels[::-1], drivers_df["shap_impact"].values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Log-Odds Impact on Repurchase Decision (SHAP)")
    ax.set_title("Push vs. Pull Psychological Forces")
    plt.tight_layout()
    st.pyplot(fig)

    st.dataframe(
        drivers_df[["construct", "description", "value", "shap_impact", "direction"]],
        use_container_width=True,
        hide_index=True,
    )

with right_col:
    st.subheader("Retention Intervention Simulator ('What-If' Test)")
    st.write("Test how reducing psychological friction alters repurchase probability:")

    free_shipping = st.checkbox("Offer Free Shipping (Freight Ratio -> 0.02)", value=True)
    early_delivery = st.checkbox("Guarantee Early Delivery (-10 days vs estimate)", value=True)
    send_voucher = st.checkbox("Send Targeted Loyalty Voucher (Voucher Rate -> 1.0)", value=False)

    intervention_payload = baseline_payload.copy()
    if free_shipping:
        intervention_payload["avg_freight_ratio"] = 0.02
    if early_delivery:
        intervention_payload["avg_delivery_delta_days"] = -10.0
        intervention_payload["late_delivery_rate"] = 0.0
    if send_voucher:
        intervention_payload["voucher_usage_rate"] = 1.0

    sim_resp = requests.post(
        f"{API_URL}/simulate",
        json={"baseline": baseline_payload, "intervention": intervention_payload},
        timeout=5,
    ).json()

    base_p = sim_resp["baseline"]["repurchase_percentage"]
    new_p = sim_resp["intervention"]["repurchase_percentage"]
    lift = sim_resp["probability_lift_pct_points"]

    st.metric(
        "Simulated Post-Intervention Probability",
        f"{new_p:.2f}%",
        delta=f"{lift:+.2f} percentage points vs. baseline ({base_p:.2f}%)",
    )
    st.info(
        f"Archetype Shift: **{sim_resp['baseline']['psych_archetype']}** → "
        f"**{sim_resp['intervention']['psych_archetype']}**"
    )
