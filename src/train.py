import json
from pathlib import Path

import joblib
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import (
    FEATURE_COLS,
    PSYCH_CLUSTER_COLS,
    build_customer_window_dataset,
    load_olist_tables,
)


def assign_readable_archetypes(kmeans_pipe: Pipeline) -> dict[int, str]:
    """Maps raw cluster IDs to human-readable behavioral personas based on centroid traits."""
    scaler = kmeans_pipe.named_steps["scaler"]
    km = kmeans_pipe.named_steps["kmeans"]
    centers = pd.DataFrame(
        scaler.inverse_transform(km.cluster_centers_),
        columns=PSYCH_CLUSTER_COLS,
    )

    used_clusters = set()
    mapping: dict[int, str] = {}

    c_inst = int(centers["max_installments"].idxmax())
    mapping[c_inst] = "Installment Planners"
    used_clusters.add(c_inst)

    rem = centers.drop(index=list(used_clusters))
    c_freight = int(rem["avg_freight_ratio"].idxmax())
    mapping[c_freight] = "Shipping-Sensitive Shoppers"
    used_clusters.add(c_freight)

    rem = centers.drop(index=list(used_clusters))
    c_night = int(rem["late_night_order_ratio"].idxmax())
    mapping[c_night] = "Late-Night Impulse Buyers"
    used_clusters.add(c_night)

    for idx in centers.index:
        if int(idx) not in mapping:
            mapping[int(idx)] = "Steady Expectation-Driven Buyers"

    return mapping


def main() -> None:
    artifacts_dir = Path("artifacts")
    processed_dir = Path("data/processed")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw Olist tables...")
    tables = load_olist_tables("data/raw")

    print("2. Building time-split datasets (no temporal leakage)...")
    train_df = build_customer_window_dataset(
        tables, cutoff_date="2018-02-01", horizon_days=90
    )
    test_df = build_customer_window_dataset(
        tables, cutoff_date="2018-05-01", horizon_days=90
    )

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    print(
        f"Train rows: {len(train_df):,} (positive rate: {train_df['will_repurchase_90d'].mean():.3%})"
    )
    print(
        f"Test rows:  {len(test_df):,} (positive rate: {test_df['will_repurchase_90d'].mean():.3%})"
    )

    print("3. Fitting psychological archetype K-Means...")
    kmeans_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=10)),
        ]
    )
    kmeans_pipe.fit(train_df[PSYCH_CLUSTER_COLS])
    archetype_map = assign_readable_archetypes(kmeans_pipe)

    train_df["psych_cluster"] = kmeans_pipe.predict(train_df[PSYCH_CLUSTER_COLS])
    test_df["psych_cluster"] = kmeans_pipe.predict(test_df[PSYCH_CLUSTER_COLS])

    model_features = FEATURE_COLS + ["psych_cluster"]
    X_train, y_train = train_df[model_features], train_df["will_repurchase_90d"]
    X_test, y_test = test_df[model_features], test_df["will_repurchase_90d"]

    print("4. Evaluating Logistic Regression baseline...")
    baseline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    baseline.fit(X_train, y_train)
    base_probs = baseline.predict_proba(X_test)[:, 1]
    print(
        f"Baseline | ROC-AUC: {roc_auc_score(y_test, base_probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_test, base_probs):.4f}"
    )

    print("5. Training LightGBM decision model & SHAP explainer...")
    lgbm_raw = LGBMClassifier(
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        verbose=-1,
    )
    lgbm_raw.fit(X_train, y_train)

    calibrated_model = CalibratedClassifierCV(lgbm_raw, method="isotonic", cv=3)
    calibrated_model.fit(X_train, y_train)
    cal_probs = calibrated_model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, cal_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, cal_probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, cal_probs)), 5),
        "test_positive_rate": round(float(y_test.mean()), 5),
        "archetype_map": {str(k): v for k, v in archetype_map.items()},
    }
    print(f"Calibrated LightGBM | {metrics}")

    explainer = shap.TreeExplainer(lgbm_raw)

    joblib.dump(calibrated_model, artifacts_dir / "calibrated_lgbm.joblib")
    joblib.dump(lgbm_raw, artifacts_dir / "raw_lgbm.joblib")
    joblib.dump(kmeans_pipe, artifacts_dir / "kmeans_pipe.joblib")
    joblib.dump(explainer, artifacts_dir / "shap_explainer.joblib")

    with open(artifacts_dir / "metadata.json", "w") as f:
        json.dump(
            {
                "feature_cols": FEATURE_COLS,
                "psych_cluster_cols": PSYCH_CLUSTER_COLS,
                "model_features": model_features,
                "metrics": metrics,
            },
            f,
            indent=2,
        )

    print("Saved all model and SHAP artifacts to ./artifacts/")


if __name__ == "__main__":
    main()
