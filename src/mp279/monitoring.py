"""Data drift (PSI) and group performance monitoring for MP279."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from mp279.cleaning import clean_dataframe, compute_imputation_medians
from mp279.config import load_params


def compute_psi(
    reference: pd.Series | np.ndarray,
    current: pd.Series | np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref_arr = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur_arr = pd.Series(current).dropna().to_numpy(dtype=float)
    if len(ref_arr) == 0 or len(cur_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref_arr, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(ref_arr, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur_arr, bins=edges)[0].astype(float)

    ref_pct = np.clip(ref_counts / len(ref_arr), eps, None)
    cur_pct = np.clip(cur_counts / len(cur_arr), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_numeric_psi(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_features: list[str],
    bins: int = 10,
) -> tuple[dict[str, float], str]:
    """Compute PSI for every numeric feature and return (psi_map, most_drifted_feature)."""
    psi_scores: dict[str, float] = {}
    for col in numeric_features:
        psi_scores[col] = round(
            compute_psi(train_df[col], later_df[col], bins=bins),
            6,
        )
    most_drifted = max(psi_scores, key=lambda k: psi_scores[k])
    return psi_scores, most_drifted


def compute_mae_by_group(
    model: Any,
    df: pd.DataFrame,
    features: list[str],
    target_col: str = "grain_kg",
    group_col: str = "block",
) -> tuple[dict[str, float], str]:
    """Compute model MAE separately for each group value and identify the worst-served group."""
    preds = np.clip(model.predict(df[features]), 0.0, None)
    eval_df = pd.DataFrame(
        {
            group_col: df[group_col].astype(str).to_numpy(),
            "y_true": df[target_col].to_numpy(dtype=float),
            "y_pred": preds,
        }
    )

    mae_by_group: dict[str, float] = {}
    for group_val, grp in eval_df.groupby(group_col, sort=True):
        mae_by_group[str(group_val)] = round(
            float(mean_absolute_error(grp["y_true"], grp["y_pred"])),
            4,
        )

    worst_group = max(mae_by_group, key=lambda k: mae_by_group[k])
    return mae_by_group, worst_group


def load_v1_model(
    params: dict[str, Any],
    tracking_uri_override: str | None = None,
    artifact_path_override: str | Path | None = None,
) -> Any:
    """Load registered model version 1 from MLflow, falling back to artifact_path if needed."""
    mlflow_cfg = params["mlflow"]
    model_cfg = params["model"]

    tracking_uri = tracking_uri_override or mlflow_cfg["tracking_uri"]
    registered_model_name = mlflow_cfg["registered_model_name"]

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    client.get_model_version(registered_model_name, "1")

    model_uri = f"models:/{registered_model_name}/1"
    try:
        return mlflow.sklearn.load_model(model_uri)
    except Exception:
        fallback_path = Path(artifact_path_override or model_cfg["artifact_path"])
        if not fallback_path.exists():
            raise
        return joblib.load(fallback_path)


def run_monitoring(
    params_path: str | Path = "params.yaml",
    tracking_uri_override: str | None = None,
    artifact_path_override: str | Path | None = None,
) -> dict[str, Any]:
    """Run PSI drift detection and per-block MAE evaluation on later.csv."""
    params = load_params(params_path)
    data_cfg = params["data"]
    model_cfg = params["model"]
    cleaning_cfg = params.get("cleaning", {})
    mon_cfg = params.get("monitoring", {})

    bins = int(mon_cfg.get("psi_bins", 10))
    features = list(model_cfg["features"])
    numeric_features = list(model_cfg["numeric_features"])
    target_col = model_cfg["target"]
    group_col = cleaning_cfg.get("unit_mixup", {}).get("group_col", "block")

    raw_train = pd.read_csv(data_cfg["raw_train"])
    raw_later = pd.read_csv(data_cfg["raw_later"])

    deduped_train = raw_train.drop_duplicates()
    sent_cfg = cleaning_cfg.get("sentinel", {})
    medians = compute_imputation_medians(
        deduped_train,
        sentinel_col=sent_cfg.get("column", "biometric_failures"),
        sentinel_val=sent_cfg.get("value", 9999),
    )

    clean_train = clean_dataframe(
        deduped_train,
        params=params,
        imputation_medians=medians,
        drop_duplicates=False,
    )
    clean_later = clean_dataframe(
        raw_later,
        params=params,
        imputation_medians=medians,
        drop_duplicates=False,
    )

    psi_scores, most_drifted_feature = compute_numeric_psi(
        clean_train,
        clean_later,
        numeric_features=numeric_features,
        bins=bins,
    )

    v1_model = load_v1_model(
        params,
        tracking_uri_override=tracking_uri_override,
        artifact_path_override=artifact_path_override,
    )
    mae_by_group, worst_served_group = compute_mae_by_group(
        v1_model,
        clean_later,
        features=features,
        target_col=target_col,
        group_col=group_col,
    )

    return {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
    }


def main() -> None:
    """CLI entry point for drift and group error monitoring."""
    report = run_monitoring()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
