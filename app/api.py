import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path("artifacts")

app = FastAPI(
    title="Customer Purchase Decision & Psychology API",
    version="1.0.0",
)

try:
    calibrated_model = joblib.load(ARTIFACTS_DIR / "calibrated_lgbm.joblib")
    kmeans_pipe = joblib.load(ARTIFACTS_DIR / "kmeans_pipe.joblib")
    shap_explainer = joblib.load(ARTIFACTS_DIR / "shap_explainer.joblib")
    with open(ARTIFACTS_DIR / "metadata.json", "r") as f:
        metadata = json.load(f)
except FileNotFoundError as exc:
    raise RuntimeError(
        "Model artifacts missing. Run `python src/train.py` first."
    ) from exc

FEATURE_COLS = metadata["feature_cols"]
PSYCH_CLUSTER_COLS = metadata["psych_cluster_cols"]
MODEL_FEATURES = metadata["model_features"]
ARCHETYPE_MAP = {int(k): v for k, v in metadata["metrics"]["archetype_map"].items()}

PSYCH_EXPLANATIONS = {
    "recency_days": ("Habit Decay", "Time elapsed since last purchase"),
    "order_count": ("Behavioral Lock-In", "Repeated habit reinforcement"),
    "total_spend": ("Cumulative Commitment", "Sunk-cost & brand trust"),
    "avg_order_value": ("Basket Anchoring", "Typical spending comfort zone"),
    "avg_freight_ratio": ("Shipping Pain Friction", "Perceived unfairness of delivery fees"),
    "max_installments": ("Mental Accounting", "Splitting cost into smaller chunks"),
    "voucher_usage_rate": ("Promo Sensitivity", "Reward-driven purchase trigger"),
    "avg_delivery_delta_days": ("Expectation Violation", "Early vs. late delivery surprise"),
    "late_delivery_rate": ("Trust Erosion", "Post-purchase regret from delays"),
    "avg_review_score": ("Emotional Valence", "Overall star satisfaction memory"),
    "review_length_mean": ("Cognitive Effort", "Engagement intensity post-purchase"),
    "review_sentiment": ("Review Emotion Valence", "Portuguese review text + star sentiment (-1 to +1)"),
    "late_night_order_ratio": ("Circadian Impulse", "Late-night low-inhibition shopping"),
    "weekend_order_ratio": ("Leisure Browsing", "Weekend exploratory purchasing"),
    "psych_cluster": ("Behavioral Archetype", "Overall psychological segment"),
}


class CustomerFeatures(BaseModel):
    recency_days: float = Field(30.0, ge=0, le=365)
    order_count: int = Field(1, ge=1, le=50)
    total_spend: float = Field(150.0, ge=0)
    avg_order_value: float = Field(150.0, ge=0)
    avg_freight_ratio: float = Field(0.15, ge=0.0, le=2.0)
    max_installments: float = Field(3.0, ge=1.0, le=24.0)
    voucher_usage_rate: float = Field(0.0, ge=0.0, le=1.0)
    avg_delivery_delta_days: float = Field(-8.0, ge=-45.0, le=45.0)
    late_delivery_rate: float = Field(0.0, ge=0.0, le=1.0)
    avg_review_score: float = Field(4.5, ge=1.0, le=5.0)
    review_length_mean: float = Field(40.0, ge=0.0, le=1000.0)
    review_sentiment: float = Field(0.5, ge=-1.0, le=1.0)
    late_night_order_ratio: float = Field(0.1, ge=0.0, le=1.0)
    weekend_order_ratio: float = Field(0.3, ge=0.0, le=1.0)


class SimulationRequest(BaseModel):
    baseline: CustomerFeatures
    intervention: CustomerFeatures


def score_customer(payload: CustomerFeatures) -> dict:
    row = pd.DataFrame([payload.model_dump()])

    cluster_id = int(kmeans_pipe.predict(row[PSYCH_CLUSTER_COLS])[0])
    row["psych_cluster"] = cluster_id
    archetype_name = ARCHETYPE_MAP.get(cluster_id, f"Cluster {cluster_id}")

    X = row[MODEL_FEATURES]
    prob = float(calibrated_model.predict_proba(X)[0, 1])

    raw_shap = shap_explainer.shap_values(X)
    if isinstance(raw_shap, list):
        shap_vals = np.array(raw_shap[1])[0]
    else:
        shap_vals = np.array(raw_shap)[0]

    drivers = []
    for feat, val, shap_v in zip(MODEL_FEATURES, X.iloc[0].values, shap_vals):
        construct, desc = PSYCH_EXPLANATIONS.get(feat, (feat, ""))
        drivers.append(
            {
                "feature": feat,
                "construct": construct,
                "description": desc,
                "value": round(float(val), 4),
                "shap_impact": round(float(shap_v), 4),
                "direction": "Increases Buy Intent" if shap_v >= 0 else "Suppresses Buy Intent",
            }
        )

    drivers_sorted = sorted(drivers, key=lambda d: abs(d["shap_impact"]), reverse=True)

    return {
        "repurchase_probability": round(prob, 4),
        "repurchase_percentage": round(prob * 100, 2),
        "psych_cluster_id": cluster_id,
        "psych_archetype": archetype_name,
        "top_drivers": drivers_sorted[:6],
        "all_drivers": drivers_sorted,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_metrics": metadata["metrics"]}


@app.post("/predict")
def predict(features: CustomerFeatures):
    try:
        return score_customer(features)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/simulate")
def simulate(req: SimulationRequest):
    try:
        base_res = score_customer(req.baseline)
        new_res = score_customer(req.intervention)
        delta_pct = round(
            new_res["repurchase_percentage"] - base_res["repurchase_percentage"], 2
        )
        return {
            "baseline": base_res,
            "intervention": new_res,
            "probability_lift_pct_points": delta_pct,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
