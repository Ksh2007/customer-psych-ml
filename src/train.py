import json
from pathlib import Path

import joblib
import numpy as np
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

CLUSTER_NAMES = {
    0: "Steady Expectation-Driven Buyer",
    1: "Installment Planner",
    2: "Shipping-Sensitive Shopper",
    3: "Late-Night Impulse Buyer",
}


def assign_semantic_cluster_names(kmeans_pipe: Pipeline) -> dict[int, str]:
    """Maps raw K-Means cluster IDs to human-readable psychological archetypes."""
    kmeans: KMeans = kmeans_pipe.named_steps["kmeans"]
    centers = kmeans.cluster_centers_
    cols = PSYCH_CLUSTER_COLS

    mapping: dict[int, str] = {}
    used_names: set[str] = set()

    # Identify highest installment cluster
    inst_idx = cols.index("max_installments")
    c_inst = int(np.argmax(centers[:, inst_idx]))
    mapping[c_inst] = "Installment Planner"
    used_names.add("Installment Planner")

    # Identify highest shipping friction cluster
    freight_idx = cols.index("avg_freight_ratio")
    remaining = [i for i in range(len(centers)) if i not in mapping]
    c_freight = max(remaining, key=lambda i: centers[i, freight_idx])
    mapping[c_freight] = "Shipping-Sensitive Shopper"
    used_names.add("Shipping-Sensitive Shopper")

    # Identify late-night impulse cluster
    night_idx = cols.index("late_night_order_ratio")
    remaining = [i for i in range(len(centers)) if i not in mapping]
    c_night = max(remaining, key=lambda i: centers[i, night_idx])
    mapping[c_night] = "Late-Night Impulse Buyer"
    used_names.add("Late-Night Impulse Buyer")

    for i in range(len(centers)):
        if i not in mapping:
            mapping[i] = "Steady Expectation-Driven Buyer"

    return mapping


def main(
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    artifacts_dir: str = "artifacts",
) -> None:
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)

    print("1. Loading raw Olist tables...")
    tables = load_olist_tables(raw_dir)

    print("2. Building time-split datasets (no temporal leakage)...")
    train_df = build_customer_window_dataset(
        tables, cutoff_date="2018-02-01", horizon_days=90
    )
    test_df = build_customer_window_dataset(
        tables, cutoff_date="2018-05-01", horizon_days=90
    )

    print(
        f"Train rows: {len(train_df):,} (positive rate: {train_df['will_repurchase_90d'].mean():.3%})"
    )
    print(
        f"Test rows:  {len(test_df):,} (positive rate: {test_df['will_repurchase_90d'].mean():.3%})"
    )

    # 3. Unsupervised Psychological Archetypes (fit strictly on train)
    print("3. Fitting psychological archetype K-Means...")
    kmeans_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=10)),
        ]
    )
    train_df["psych_cluster"] = kmeans_pipe.fit_predict(train_df[PSYCH_CLUSTER_COLS])
    test_df["psych_cluster"] = kmeans_pipe.predict(test_df[PSYCH_CLUSTER_COLS])
    cluster_name_map = assign_semantic_cluster_names(kmeans_pipe)

    train_df.to_parquet(Path(processed_dir) / "train.parquet", index=False)
    test_df.to_parquet(Path(processed_dir) / "test.parquet", index=False)

    model_features = FEATURE_COLS + ["psych_cluster"]
    X_train, y_train = train_df[model_features], train_df["will_repurchase_90d"]
    X_test, y_test = test_df[model_features], test_df["will_repurchase_90d"]

    # 4. Baseline Logistic Regression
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
        f"   Baseline -> ROC-AUC: {roc_auc_score(y_test, base_probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_test, base_probs):.4f}"
    )

    # 5. Primary Model: Platt-Calibrated LightGBM (smooth probabilities for low base rates)
    print("5. Training Sigmoid-Calibrated LightGBM...")
    raw_lgbm = LGBMClassifier(
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        min_child_samples=40,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        verbose=-1,
    )
    raw_lgbm.fit(X_train, y_train)

    calibrated_lgbm = CalibratedClassifierCV(
        estimator=raw_lgbm, method="sigmoid", cv=3
    )
    calibrated_lgbm.fit(X_train, y_train)

    lgbm_probs = calibrated_lgbm.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, lgbm_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, lgbm_probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, lgbm_probs)), 5),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "base_repurchase_rate": round(float(y_test.mean()), 5),
    }
    print(
        f"   LightGBM -> ROC-AUC: {metrics['roc_auc']} | "
        f"PR-AUC: {metrics['pr_auc']} | Brier: {metrics['brier_score']}"
    )

    # 6. SHAP TreeExplainer on underlying booster
    print("6. Saving model, SHAP explainer, and metadata artifacts...")
    explainer = shap.TreeExplainer(raw_lgbm)

    joblib.dump(calibrated_lgbm, Path(artifacts_dir) / "calibrated_lgbm.joblib")
    joblib.dump(raw_lgbm, Path(artifacts_dir) / "raw_lgbm.joblib")
    joblib.dump(kmeans_pipe, Path(artifacts_dir) / "kmeans_pipe.joblib")
    joblib.dump(explainer, Path(artifacts_dir) / "shap_explainer.joblib")

    metadata = {
        "feature_cols": model_features,
        "model_features": model_features,
        "psych_cluster_cols": PSYCH_CLUSTER_COLS,
        "cluster_names": {str(k): v for k, v in cluster_name_map.items()},
        "metrics": metrics,
    }
    with open(Path(artifacts_dir) / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Done! Artifacts exported to:", artifacts_dir)


if __name__ == "__main__":
    main()
