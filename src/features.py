from pathlib import Path

import pandas as pd

from sentiment import extract_review_sentiment

FEATURE_COLS = [
    "recency_days",
    "order_count",
    "total_spend",
    "avg_order_value",
    "avg_freight_ratio",
    "max_installments",
    "voucher_usage_rate",
    "avg_delivery_delta_days",
    "late_delivery_rate",
    "avg_review_score",
    "review_length_mean",
    "review_sentiment",
    "late_night_order_ratio",
    "weekend_order_ratio",
]

PSYCH_CLUSTER_COLS = [
    "avg_freight_ratio",
    "max_installments",
    "avg_delivery_delta_days",
    "late_night_order_ratio",
    "avg_review_score",
]


def load_olist_tables(raw_dir: str | Path = "data/raw") -> dict[str, pd.DataFrame]:
    raw_path = Path(raw_dir)
    orders = pd.read_csv(
        raw_path / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    customers = pd.read_csv(raw_path / "olist_customers_dataset.csv")
    items = pd.read_csv(raw_path / "olist_order_items_dataset.csv")
    payments = pd.read_csv(raw_path / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(raw_path / "olist_order_reviews_dataset.csv")

    return {
        "orders": orders,
        "customers": customers,
        "items": items,
        "payments": payments,
        "reviews": reviews,
    }


def build_customer_window_dataset(
    tables: dict[str, pd.DataFrame],
    cutoff_date: str = "2018-05-01",
    horizon_days: int = 90,
) -> pd.DataFrame:
    """
    Constructs leakage-free customer psychological & behavioral features up to `cutoff_date`,
    and predicts repeat purchase within `(cutoff_date, cutoff_date + horizon_days]`.
    """
    cutoff = pd.Timestamp(cutoff_date)
    horizon_end = cutoff + pd.Timedelta(days=horizon_days)

    orders = tables["orders"].merge(
        tables["customers"][["customer_id", "customer_unique_id"]],
        on="customer_id",
        how="inner",
    )
    orders = orders[~orders["order_status"].isin(["canceled", "unavailable"])].copy()

    hist_orders = orders[orders["order_purchase_timestamp"] < cutoff].copy()
    future_orders = orders[
        (orders["order_purchase_timestamp"] >= cutoff)
        & (orders["order_purchase_timestamp"] < horizon_end)
    ].copy()

    future_buyers = set(future_orders["customer_unique_id"].unique())

    # Aggregate order-level item metrics (Price & Shipping Friction)
    items_agg = (
        tables["items"]
        .groupby("order_id", as_index=False)
        .agg(
            order_price=("price", "sum"),
            order_freight=("freight_value", "sum"),
        )
    )
    items_agg["freight_ratio"] = items_agg["order_freight"] / (
        items_agg["order_price"] + 1e-5
    )

    # Aggregate order-level payment metrics (Mental Accounting & Credit Framing)
    pay_agg = (
        tables["payments"]
        .groupby("order_id", as_index=False)
        .agg(
            max_installments=("payment_installments", "max"),
            used_voucher=("payment_type", lambda s: int("voucher" in set(s))),
        )
    )

    # Aggregate order-level review metrics & Portuguese sentiment
    rev_agg = extract_review_sentiment(tables["reviews"], mode="lexicon")

    # Merge order-level signals onto historical orders
    df = (
        hist_orders.merge(items_agg, on="order_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
        .merge(rev_agg, on="order_id", how="left")
    )

    # Trust & Expectation Gap (positive = delivered late, negative = delivered early)
    delivery_delta = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0
    df["delivery_delta_days"] = delivery_delta.clip(-45, 45)
    df["is_late"] = (df["delivery_delta_days"] > 0).astype(float)

    # Impulse / Circadian Timing Signals
    purchase_hour = df["order_purchase_timestamp"].dt.hour
    df["is_late_night"] = ((purchase_hour >= 22) | (purchase_hour <= 4)).astype(float)
    df["is_weekend"] = (df["order_purchase_timestamp"].dt.dayofweek >= 5).astype(float)

    # Aggregate to customer_unique_id level
    cust = (
        df.groupby("customer_unique_id", as_index=False)
        .agg(
            last_purchase=("order_purchase_timestamp", "max"),
            order_count=("order_id", "nunique"),
            total_spend=("order_price", "sum"),
            avg_order_value=("order_price", "mean"),
            avg_freight_ratio=("freight_ratio", "mean"),
            max_installments=("max_installments", "max"),
            voucher_usage_rate=("used_voucher", "mean"),
            avg_delivery_delta_days=("delivery_delta_days", "mean"),
            late_delivery_rate=("is_late", "mean"),
            avg_review_score=("review_score", "mean"),
            review_length_mean=("review_length", "mean"),
            review_sentiment=("review_sentiment", "mean"),
            late_night_order_ratio=("is_late_night", "mean"),
            weekend_order_ratio=("is_weekend", "mean"),
        )
    )

    cust["recency_days"] = (
        cutoff - cust["last_purchase"]
    ).dt.total_seconds() / 86400.0

    # Complete NaN-safe fallbacks for all numeric features
    fill_defaults = {
        "recency_days": 0.0,
        "order_count": 1,
        "total_spend": 0.0,
        "avg_order_value": 0.0,
        "avg_freight_ratio": 0.15,
        "max_installments": 1.0,
        "voucher_usage_rate": 0.0,
        "avg_delivery_delta_days": -10.0,
        "late_delivery_rate": 0.0,
        "avg_review_score": 4.0,
        "review_length_mean": 0.0,
        "review_sentiment": 0.0,
        "late_night_order_ratio": 0.0,
        "weekend_order_ratio": 0.0,
    }
    cust = cust.fillna(value=fill_defaults)

    # Target: repeat purchase in future window
    cust["will_repurchase_90d"] = (
        cust["customer_unique_id"].isin(future_buyers).astype(int)
    )

    return cust.drop(columns=["last_purchase"])
