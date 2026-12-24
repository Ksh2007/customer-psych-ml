import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from features import FEATURE_COLS, build_customer_window_dataset
from sentiment import extract_review_sentiment, score_portuguese_lexicon


@pytest.fixture
def synthetic_olist_tables() -> dict[str, pd.DataFrame]:
    """Creates a realistic miniature relational Olist schema for fast CI testing."""
    rng = np.random.default_rng(42)
    n_customers = 60
    orders_rows = []
    customers_rows = []
    items_rows = []
    payments_rows = []
    reviews_rows = []

    order_idx = 1
    for c_idx in range(1, n_customers + 1):
        unique_id = f"uniq_{c_idx:03d}"
        n_hist = int(rng.choice([1, 2], p=[0.7, 0.3]))
        for _ in range(n_hist):
            oid = f"ord_{order_idx:04d}"
            cid = f"cust_{order_idx:04d}"
            purchase_ts = pd.Timestamp("2018-01-15") + pd.Timedelta(
                days=int(rng.integers(0, 95)), hours=int(rng.integers(0, 24))
            )
            est_ts = purchase_ts + pd.Timedelta(days=12)
            deliv_ts = est_ts + pd.Timedelta(days=int(rng.integers(-8, 6)))

            orders_rows.append(
                {
                    "order_id": oid,
                    "customer_id": cid,
                    "order_status": "delivered",
                    "order_purchase_timestamp": purchase_ts,
                    "order_approved_at": purchase_ts + pd.Timedelta(hours=1),
                    "order_delivered_customer_date": deliv_ts,
                    "order_estimated_delivery_date": est_ts,
                }
            )
            customers_rows.append(
                {
                    "customer_id": cid,
                    "customer_unique_id": unique_id,
                    "customer_city": "sao paulo",
                    "customer_state": "SP",
                }
            )
            items_rows.append(
                {
                    "order_id": oid,
                    "product_id": f"prod_{rng.integers(1, 20)}",
                    "price": float(rng.uniform(40, 300)),
                    "freight_value": float(rng.uniform(10, 45)),
                }
            )
            payments_rows.append(
                {
                    "order_id": oid,
                    "payment_type": rng.choice(["credit_card", "boleto", "voucher"]),
                    "payment_installments": int(rng.integers(1, 10)),
                    "payment_value": float(rng.uniform(50, 340)),
                }
            )
            reviews_rows.append(
                {
                    "order_id": oid,
                    "review_score": int(rng.choice([1, 3, 4, 5], p=[0.1, 0.1, 0.3, 0.5])),
                    "review_comment_message": rng.choice(
                        [
                            "Entrega muito rápida, produto perfeito!",
                            "Não gostei, chegou com atraso e quebrado.",
                            "",
                        ]
                    ),
                }
            )
            order_idx += 1

        if c_idx % 4 == 0:
            oid = f"ord_{order_idx:04d}"
            cid = f"cust_{order_idx:04d}"
            future_ts = pd.Timestamp("2018-05-10") + pd.Timedelta(
                days=int(rng.integers(0, 60))
            )
            orders_rows.append(
                {
                    "order_id": oid,
                    "customer_id": cid,
                    "order_status": "delivered",
                    "order_purchase_timestamp": future_ts,
                    "order_approved_at": future_ts + pd.Timedelta(hours=1),
                    "order_delivered_customer_date": future_ts + pd.Timedelta(days=5),
                    "order_estimated_delivery_date": future_ts + pd.Timedelta(days=10),
                }
            )
            customers_rows.append(
                {
                    "customer_id": cid,
                    "customer_unique_id": unique_id,
                    "customer_city": "sao paulo",
                    "customer_state": "SP",
                }
            )
            order_idx += 1

    return {
        "orders": pd.DataFrame(orders_rows),
        "customers": pd.DataFrame(customers_rows),
        "items": pd.DataFrame(items_rows),
        "payments": pd.DataFrame(payments_rows),
        "reviews": pd.DataFrame(reviews_rows),
    }


def test_portuguese_sentiment_lexicon():
    pos = score_portuguese_lexicon("Produto ótimo, entrega antes do prazo! Recomendo.")
    neg = score_portuguese_lexicon("Péssimo, produto quebrado e com atraso.")
    negated = score_portuguese_lexicon("Não recomendo, não gostei da qualidade.")
    empty = score_portuguese_lexicon("")

    assert pos > 0.5
    assert neg < -0.5
    assert negated < 0.0
    assert empty == 0.0


def test_extract_review_sentiment_schema():
    df = pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "review_score": [5, 1],
            "review_comment_message": ["Adorei, perfeito!", "Horrível, nunca mais."],
        }
    )
    out = extract_review_sentiment(df, mode="lexicon")
    assert list(out.columns) == [
        "order_id",
        "review_score",
        "review_length",
        "review_sentiment",
    ]
    assert out.loc[out["order_id"] == "o1", "review_sentiment"].iloc[0] > 0.5
    assert out.loc[out["order_id"] == "o2", "review_sentiment"].iloc[0] < -0.5


def test_leakage_free_feature_builder(synthetic_olist_tables):
    ds = build_customer_window_dataset(
        synthetic_olist_tables,
        cutoff_date="2018-05-01",
        horizon_days=90,
    )
    assert len(ds) == 60
    assert ds["customer_unique_id"].nunique() == 60

    for col in FEATURE_COLS + ["will_repurchase_90d"]:
        assert col in ds.columns
        assert ds[col].isna().sum() == 0

    assert (ds["recency_days"] > 0).all()
    assert set(ds["will_repurchase_90d"].unique()) == {0, 1}


def test_end_to_end_training_and_fastapi_serving(
    synthetic_olist_tables, tmp_path, monkeypatch
):
    """Trains a mini model into tmp_path/artifacts and tests FastAPI endpoints."""
    import json

    import joblib
    import shap
    from fastapi.testclient import TestClient
    from lightgbm import LGBMClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.cluster import KMeans
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from features import PSYCH_CLUSTER_COLS

    monkeypatch.chdir(tmp_path)
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()

    df = build_customer_window_dataset(
        synthetic_olist_tables, cutoff_date="2018-05-01", horizon_days=90
    )

    kmeans_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=5)),
        ]
    )
    kmeans_pipe.fit(df[PSYCH_CLUSTER_COLS])
    df["psych_cluster"] = kmeans_pipe.predict(df[PSYCH_CLUSTER_COLS])

    model_features = FEATURE_COLS + ["psych_cluster"]
    X, y = df[model_features], df["will_repurchase_90d"]

    lgbm_raw = LGBMClassifier(n_estimators=15, random_state=42, verbose=-1)
    lgbm_raw.fit(X, y)

    cal_model = CalibratedClassifierCV(lgbm_raw, method="sigmoid", cv=2)
    cal_model.fit(X, y)
    explainer = shap.TreeExplainer(lgbm_raw)

    joblib.dump(cal_model, artifacts_dir / "calibrated_lgbm.joblib")
    joblib.dump(kmeans_pipe, artifacts_dir / "kmeans_pipe.joblib")
    joblib.dump(explainer, artifacts_dir / "shap_explainer.joblib")

    with open(artifacts_dir / "metadata.json", "w") as f:
        json.dump(
            {
                "feature_cols": FEATURE_COLS,
                "psych_cluster_cols": PSYCH_CLUSTER_COLS,
                "model_features": model_features,
                "metrics": {
                    "roc_auc": 0.75,
                    "pr_auc": 0.40,
                    "archetype_map": {
                        "0": "Low-Friction Loyalists",
                        "1": "Installment Planners",
                        "2": "Shipping-Sensitive Shoppers",
                        "3": "Late-Night Impulse Buyers",
                    },
                },
            },
            f,
        )

    if "app.api" in sys.modules:
        del sys.modules["app.api"]
    from app.api import app

    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    sample_customer = {
        "recency_days": 20.0,
        "order_count": 2,
        "total_spend": 320.0,
        "avg_order_value": 160.0,
        "avg_freight_ratio": 0.25,
        "max_installments": 6.0,
        "voucher_usage_rate": 0.0,
        "avg_delivery_delta_days": 3.0,
        "late_delivery_rate": 0.5,
        "avg_review_score": 3.5,
        "review_length_mean": 65.0,
        "review_sentiment": -0.2,
        "late_night_order_ratio": 0.5,
        "weekend_order_ratio": 0.5,
    }
    pred_resp = client.post("/predict", json=sample_customer)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert 0.0 <= pred_data["repurchase_probability"] <= 1.0
    assert len(pred_data["top_drivers"]) == 6
    assert "psych_archetype" in pred_data

    improved_customer = {
        **sample_customer,
        "avg_freight_ratio": 0.02,
        "avg_delivery_delta_days": -10.0,
        "late_delivery_rate": 0.0,
    }
    sim_resp = client.post(
        "/simulate",
        json={"baseline": sample_customer, "intervention": improved_customer},
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert "probability_lift_pct_points" in sim_data
