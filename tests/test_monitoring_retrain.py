"""Unit tests for drift monitoring, v2 retraining, and Ops manifests (synthetic data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient

from mp279.config import load_params
from mp279.data_checks import compute_file_sha256
from mp279.monitoring import compute_mae_by_group, compute_numeric_psi, compute_psi
from mp279.retrain import retrain_and_evaluate, split_later_by_date
from mp279.train import train_and_register


def test_compute_psi_detects_shift() -> None:
    rng = np.random.default_rng(123)
    ref = pd.DataFrame(
        {
            "temp_c": rng.normal(25.0, 4.0, size=200),
            "cards_attached": rng.normal(1000.0, 150.0, size=200),
        }
    )
    cur = pd.DataFrame(
        {
            "temp_c": rng.normal(45.0, 4.0, size=100),
            "cards_attached": rng.normal(1000.0, 150.0, size=100),
        }
    )

    assert compute_psi(ref["cards_attached"], ref["cards_attached"]) < 1e-4
    psi_map, most_drifted = compute_numeric_psi(ref, cur, ["temp_c", "cards_attached"], bins=10)
    assert most_drifted == "temp_c"
    assert psi_map["temp_c"] > psi_map["cards_attached"]
    assert psi_map["temp_c"] > 1.0


def test_compute_mae_by_group_identifies_worst_group() -> None:
    class _ZeroModel:
        def predict(self, df: pd.DataFrame) -> np.ndarray:
            return np.full(len(df), 500.0)

    df = pd.DataFrame(
        {
            "cards_attached": [1000, 1000, 1000, 1000],
            "block": ["Block North", "Block North", "Block East", "Block East"],
            "grain_kg": [510.0, 490.0, 700.0, 720.0],
        }
    )
    mae_map, worst = compute_mae_by_group(
        _ZeroModel(),
        df,
        features=["cards_attached"],
        target_col="grain_kg",
        group_col="block",
    )
    assert mae_map["Block North"] == 10.0
    assert mae_map["Block East"] == 210.0
    assert worst == "Block East"


def test_split_later_by_date_preserves_chronological_order() -> None:
    df = pd.DataFrame(
        {
            "record_id": ["R3", "R1", "R4", "R2", "R5", "R6", "R7", "R8", "R9", "R10"],
            "date": [
                "2026-07-03",
                "2026-07-01",
                "2026-07-04",
                "2026-07-02",
                "2026-07-05",
                "2026-07-06",
                "2026-07-07",
                "2026-07-08",
                "2026-07-09",
                "2026-07-10",
            ],
            "val": list(range(10)),
        }
    )
    train_70, check_30 = split_later_by_date(df, train_fraction=0.7)
    assert len(train_70) == 7
    assert len(check_30) == 3
    assert train_70["date"].max() <= check_30["date"].min()


def test_retrain_and_evaluate_registers_v2_and_applies_rule(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_train = 60
    n_later = 40
    n_hold = 6

    def _make_df(n: int, start_date: str, temp_mean: float, prefix: str, shift_east: float = 0.0) -> pd.DataFrame:
        blocks = ["Block North", "Block South", "Block East"] * (n // 3) + ["Block North"] * (n % 3)
        areas = ["urban", "rural", "tribal"] * (n // 3) + ["urban"] * (n % 3)
        cards = rng.integers(300, 1800, size=n)
        hours = rng.uniform(3.5, 9.5, size=n)
        bio = rng.integers(0, 60, size=n)
        temp = rng.normal(temp_mean, 4.0, size=n)
        stock = rng.uniform(500.0, 2500.0, size=n)
        days = rng.integers(0, 30, size=n)
        grain = 300.0 + 0.3 * cards + 20.0 * hours - 5.0 * temp + 0.1 * stock + rng.normal(0, 5.0, n)
        for i, b in enumerate(blocks):
            if b == "Block East":
                grain[i] += shift_east
        return pd.DataFrame(
            {
                "record_id": [f"{prefix}{i:04d}" for i in range(n)],
                "date": pd.date_range(start_date, periods=n, freq="D").strftime("%Y-%m-%d"),
                "cards_attached": cards,
                "working_hours": hours,
                "biometric_failures": bio,
                "temp_c": temp,
                "stock_kg_morning": stock,
                "days_to_month_end": days,
                "shop_area": areas,
                "block": blocks,
                "grain_kg": grain,
            }
        )

    train_csv = tmp_path / "train.csv"
    later_csv = tmp_path / "later.csv"
    holdout_csv = tmp_path / "holdout.csv"
    _make_df(n_train, "2026-01-01", 25.0, "T").to_csv(train_csv, index=False)
    _make_df(n_later, "2026-07-01", 45.0, "L", shift_east=150.0).to_csv(later_csv, index=False)
    _make_df(n_hold, "2026-09-01", 45.0, "H").drop(columns=["grain_kg"]).to_csv(holdout_csv, index=False)

    params = load_params("params.yaml")
    db_path = tmp_path / "ops_mlflow.db"
    artifact_path = tmp_path / "model.joblib"
    out_csv = tmp_path / "holdout_predictions.csv"

    params["data"]["raw_train"] = str(train_csv)
    params["data"]["raw_later"] = str(later_csv)
    params["data"]["holdout"] = str(holdout_csv)
    params["model"]["artifact_path"] = str(artifact_path)
    params["model"]["cv_folds"] = 3
    params["model"]["candidates"] = [
        {"name": "ridge_1", "type": "ridge", "params": {"alpha": 1.0}},
        {"name": "poly2_ridge_10", "type": "poly_ridge", "params": {"degree": 2, "alpha": 10.0}},
        {"name": "ridge_10", "type": "ridge", "params": {"alpha": 10.0}},
    ]
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    params["mlflow"]["tracking_uri"] = tracking_uri
    params["mlflow"]["experiment_name"] = "test-ops-exp"
    params["mlflow"]["registered_model_name"] = "test-ops-model"
    params["prediction"]["output_path"] = str(out_csv)

    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")

    train_and_register(params_path)
    summary = retrain_and_evaluate(params_path)

    assert summary["most_drifted_feature"] == "temp_c"
    assert summary["worst_served_group"] == "Block East"
    assert summary["v2_version"] == 2
    assert summary["decision"] in {"promote", "keep"}

    expected_decision = (
        "promote"
        if (summary["mae_v1_on_check"] - summary["mae_v2_on_check"]) / summary["mae_v1_on_check"] >= 0.08
        else "keep"
    )
    assert summary["decision"] == expected_decision
    assert summary["champion_version"] == (2 if expected_decision == "promote" else 1)

    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions("name='test-ops-model'")
    assert len(versions) == 2
    v2_run = client.get_run(summary["v2_run_id"])
    assert v2_run.data.params["data_sha256"] == compute_file_sha256(train_csv)
    assert any("mae" in k.lower() for k in v2_run.data.metrics)


def test_k8s_and_ci_configs_match_problem_spec() -> None:
    dep = yaml.safe_load(Path("k8s/deployment.yaml").read_text(encoding="utf-8"))
    svc = yaml.safe_load(Path("k8s/service.yaml").read_text(encoding="utf-8"))
    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert dep["metadata"]["name"] == "mp279-api"
    assert dep["spec"]["replicas"] == 4
    pod_labels = dep["spec"]["template"]["metadata"]["labels"]
    assert dep["spec"]["selector"]["matchLabels"] == pod_labels

    container = dep["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "mp279-api:1.0"
    assert container["ports"][0]["containerPort"] == 8000
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["initialDelaySeconds"] > container["readinessProbe"]["initialDelaySeconds"]

    assert svc["metadata"]["name"] == "mp279-svc"
    assert svc["spec"]["selector"] == pod_labels
    assert svc["spec"]["ports"][0]["port"] == 80
    assert svc["spec"]["ports"][0]["targetPort"] == 8000

    assert ci_text.lstrip().startswith("on:")
    assert "pytest" in ci_text
