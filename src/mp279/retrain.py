"""Retraining, promotion evaluation, and MLflow registry update (v2) for MP279."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from mp279.cleaning import clean_dataframe, compute_imputation_medians
from mp279.config import load_params
from mp279.data_checks import compute_file_sha256
from mp279.monitoring import compute_mae_by_group, compute_numeric_psi, load_v1_model
from mp279.predict import predict_holdout
from mp279.train import build_pipeline, evaluate_candidate


def split_later_by_date(
    later_df: pd.DataFrame,
    date_col: str = "date",
    id_col: str = "record_id",
    train_fraction: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort later data chronologically and split into retraining and check slices."""
    sort_cols = [date_col, id_col] if id_col in later_df.columns else [date_col]
    sorted_df = later_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    split_idx = int(len(sorted_df) * train_fraction)
    split_idx = max(1, min(split_idx, len(sorted_df) - 1))
    return sorted_df.iloc[:split_idx].copy(), sorted_df.iloc[split_idx:].copy()


def _ensure_writable_artifact_location(tracking_uri: str, experiment_name: str) -> None:
    """Repoint an unreachable file: artifact_location from another machine to local mlruns."""
    if not tracking_uri.startswith("sqlite:///"):
        return
    db_path = Path(tracking_uri.removeprefix("sqlite:///"))
    if not db_path.exists():
        return

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT experiment_id, artifact_location FROM experiments WHERE name = ?",
            (experiment_name,),
        ).fetchone()
        if row is None:
            return
        exp_id, artifact_loc = row
        if not artifact_loc or not artifact_loc.startswith("file:"):
            return

        parsed = urlparse(artifact_loc)
        raw_path = unquote(parsed.path or "")
        if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
            raw_path = raw_path[1:]
        local_target = Path(raw_path)
        try:
            local_target.mkdir(parents=True, exist_ok=True)
            return
        except OSError:
            new_dir = (Path.cwd() / "mlruns" / str(exp_id)).resolve()
            new_dir.mkdir(parents=True, exist_ok=True)
            conn.execute(
                "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                (new_dir.as_uri(), exp_id),
            )
            conn.commit()


def _resolve_v2_candidate(
    params: dict[str, Any],
    tracking_uri: str,
) -> dict[str, Any]:
    """Pick the v1 winning candidate configuration (or fallback to best candidate)."""
    model_cfg = params["model"]
    mlflow_cfg = params["mlflow"]
    candidates = list(model_cfg["candidates"])

    client = MlflowClient(tracking_uri=tracking_uri)
    registered_model_name = mlflow_cfg["registered_model_name"]
    v1_mv = client.get_model_version(registered_model_name, "1")
    v1_run = client.get_run(v1_mv.run_id)
    v1_model_name = v1_run.data.params.get("model_name")

    for cand in candidates:
        if cand["name"] == v1_model_name:
            return cand
    return candidates[0]


def retrain_and_evaluate(
    params_path: str | Path = "params.yaml",
    tracking_uri_override: str | None = None,
    artifact_path_override: str | Path | None = None,
    output_path_override: str | Path | None = None,
) -> dict[str, Any]:
    """Retrain v2 on cleaned train + first 70% of later.csv and apply the 8% rule."""
    params = load_params(params_path)
    data_cfg = params["data"]
    cleaning_cfg = params.get("cleaning", {})
    model_cfg = params["model"]
    mlflow_cfg = params["mlflow"]
    mon_cfg = params.get("monitoring", {})

    target_col = model_cfg["target"]
    features = list(model_cfg["features"])
    numeric_features = list(model_cfg["numeric_features"])
    categorical_features = list(model_cfg["categorical_features"])
    random_state = int(model_cfg.get("random_state", 42))
    test_size = float(model_cfg.get("test_size", 0.2))
    cv_folds = int(model_cfg.get("cv_folds", 5))

    date_col = cleaning_cfg.get("date_col", "date")
    id_col = cleaning_cfg.get("id_col", "record_id")
    group_col = cleaning_cfg.get("unit_mixup", {}).get("group_col", "block")
    bins = int(mon_cfg.get("psi_bins", 10))
    train_fraction = float(mon_cfg.get("later_train_fraction", 0.7))
    min_improvement = float(mon_cfg.get("promotion_min_improvement", 0.08))

    raw_train_path = Path(data_cfg["raw_train"])
    data_sha256 = compute_file_sha256(raw_train_path)
    raw_train = pd.read_csv(raw_train_path)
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

    tracking_uri = tracking_uri_override or mlflow_cfg["tracking_uri"]
    experiment_name = mlflow_cfg["experiment_name"]
    registered_model_name = mlflow_cfg["registered_model_name"]
    champion_alias = mlflow_cfg.get("champion_alias", "champion")

    v1_model = load_v1_model(
        params,
        tracking_uri_override=tracking_uri,
        artifact_path_override=artifact_path_override,
    )
    mae_by_group, worst_served_group = compute_mae_by_group(
        v1_model,
        clean_later,
        features=features,
        target_col=target_col,
        group_col=group_col,
    )

    later_train_df, later_check_df = split_later_by_date(
        clean_later,
        date_col=date_col,
        id_col=id_col,
        train_fraction=train_fraction,
    )

    v1_check_preds = np.clip(v1_model.predict(later_check_df[features]), 0.0, None)
    mae_v1_on_check = float(mean_absolute_error(later_check_df[target_col], v1_check_preds))

    retrain_df = pd.concat([clean_train, later_train_df], ignore_index=True)
    X_full = retrain_df[features]
    y_full = retrain_df[target_col]
    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=test_size,
        random_state=random_state,
    )

    candidate = _resolve_v2_candidate(params, tracking_uri=tracking_uri)
    pipeline = build_pipeline(
        candidate,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        random_state=random_state,
    )
    v2_model, metrics = evaluate_candidate(
        pipeline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_full=X_full,
        y_full=y_full,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    v2_check_preds = np.clip(v2_model.predict(later_check_df[features]), 0.0, None)
    mae_v2_on_check = float(mean_absolute_error(later_check_df[target_col], v2_check_preds))
    rel_improvement = (mae_v1_on_check - mae_v2_on_check) / mae_v1_on_check if mae_v1_on_check > 0 else 0.0
    decision = "promote" if rel_improvement >= min_improvement else "keep"

    _ensure_writable_artifact_location(tracking_uri, experiment_name)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    cand_params = candidate.get("params", {})

    with mlflow.start_run(run_name=f"{candidate['name']}_v2_retrain") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_name", candidate["name"])
        mlflow.log_param("model_type", candidate["type"])
        mlflow.log_param("stage", "v2_retrain")
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_rows", len(retrain_df))
        mlflow.log_param("n_train_rows", len(clean_train))
        mlflow.log_param("n_later_train_rows", len(later_train_df))
        mlflow.log_param("n_later_check_rows", len(later_check_df))
        mlflow.log_param("n_features", len(features))
        mlflow.log_param("promotion_decision", decision)
        for k, v in cand_params.items():
            mlflow.log_param(f"hp_{k}", v)

        all_metrics = {
            **metrics,
            "mae_v1_on_check": mae_v1_on_check,
            "mae_v2_on_check": mae_v2_on_check,
            "mae_check_improvement_pct": rel_improvement * 100.0,
        }
        mlflow.log_metrics(all_metrics)
        model_info = mlflow.sklearn.log_model(
            v2_model,
            name="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    mv = mlflow.register_model(model_info.model_uri, registered_model_name)
    client = MlflowClient(tracking_uri=tracking_uri)
    v2_version = int(mv.version)

    if decision == "promote":
        client.set_registered_model_alias(
            name=registered_model_name,
            alias=champion_alias,
            version=str(v2_version),
        )
        artifact_path = Path(artifact_path_override or model_cfg["artifact_path"])
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v2_model, artifact_path)
        predict_holdout(
            params_path=params_path,
            tracking_uri_override=tracking_uri,
            artifact_path_override=artifact_path,
            output_path_override=output_path_override,
        )
        champion_version = v2_version
    else:
        champ_mv = client.get_model_version_by_alias(registered_model_name, champion_alias)
        champion_version = int(champ_mv.version)

    return {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": round(mae_v1_on_check, 4),
        "mae_v2_on_check": round(mae_v2_on_check, 4),
        "improvement_pct": round(rel_improvement * 100.0, 2),
        "decision": decision,
        "v2_run_id": v2_run_id,
        "v2_version": v2_version,
        "champion_version": champion_version,
    }


def main() -> None:
    """CLI entry point for v2 retraining and promotion evaluation."""
    summary = retrain_and_evaluate()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
