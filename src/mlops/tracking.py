"""
tracking.py

Local MLflow experiment tracking for SARIMAX and XGBoost forecasting runs.
Uses a local file-store backend (`mlruns/` by default) — no remote server or
cloud tracking service required.
"""

from __future__ import annotations

import json
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MLRUNS_DIR = REPO_ROOT / "mlruns"
DEFAULT_EXPERIMENT_NAME = "cloud-cost-optimizer"


@dataclass(frozen=True)
class TrackedRun:
    run_id: str
    experiment_id: str
    tracking_uri: str
    artifact_uri: str


def resolve_tracking_uri(tracking_dir: Path | str | None = None) -> str:
    """Returns a valid `file:///...` URI for local MLflow storage."""
    target = Path(tracking_dir) if tracking_dir is not None else DEFAULT_MLRUNS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve().as_uri()


def configure_mlflow(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_dir: Path | str | None = None,
) -> tuple[str, str]:
    """Configures MLflow tracking URI + experiment and returns `(experiment_id, tracking_uri)`."""
    uri = resolve_tracking_uri(tracking_dir)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.set_experiment(experiment_name)
    return exp.experiment_id, uri


def _clean_params(params: dict[str, Any]) -> dict[str, str | int | float | bool]:
    cleaned: dict[str, str | int | float | bool] = {}
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        elif isinstance(v, (list, tuple)):
            cleaned[k] = json.dumps(list(v))
        else:
            cleaned[k] = str(v)
    return cleaned


def _clean_metrics(metrics: dict[str, float | int | None]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metrics.items():
        if v is None:
            continue
        out[k] = float(v)
    return out


def _log_extra_artifacts(extra_artifacts: dict[str, Path | str] | None) -> None:
    if not extra_artifacts:
        return
    for artifact_subdir, file_path in extra_artifacts.items():
        p = Path(file_path)
        if p.exists():
            mlflow.log_artifact(str(p), artifact_path=artifact_subdir)


def log_sarimax_run(
    spec: dict[str, Any],
    metrics: dict[str, float | int | None],
    run_name: str = "sarimax",
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_dir: Path | str | None = None,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
    extra_artifacts: dict[str, Path | str] | None = None,
) -> TrackedRun:
    """
    Logs a SARIMAX training/evaluation run + serialized lightweight spec
    artifact to local MLflow. Never alters `models/production/sarimax_cpu_model.pkl`.
    """
    exp_id, uri = configure_mlflow(experiment_name=experiment_name, tracking_dir=tracking_dir)

    base_params: dict[str, Any] = {
        "model_type": "sarimax",
        "order": spec.get("order"),
        "seasonal_order": spec.get("seasonal_order"),
        "exog_columns": spec.get("exog_columns", []),
        "converged": spec.get("converged"),
        "n_params": len(spec.get("params", [])) if spec.get("params") is not None else 0,
    }
    if params:
        base_params.update(params)

    base_tags = {"model_family": "sarimax"}
    if tags:
        base_tags.update({k: str(v) for k, v in tags.items()})

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(base_tags)
        mlflow.log_params(_clean_params(base_params))
        cleaned_metrics = _clean_metrics(metrics)
        if cleaned_metrics:
            mlflow.log_metrics(cleaned_metrics)

        with tempfile.TemporaryDirectory() as tmp:
            spec_file = Path(tmp) / "sarimax_model_spec.pkl"
            with open(spec_file, "wb") as f:
                pickle.dump(spec, f)
            mlflow.log_artifact(str(spec_file), artifact_path="model")

            meta_file = Path(tmp) / "model_metadata.json"
            serializable_spec = {
                "order": list(spec["order"]) if spec.get("order") is not None else None,
                "seasonal_order": list(spec["seasonal_order"]) if spec.get("seasonal_order") is not None else None,
                "exog_columns": list(spec.get("exog_columns", [])),
                "converged": spec.get("converged"),
            }
            meta_file.write_text(json.dumps(serializable_spec, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(meta_file), artifact_path="model")

        _log_extra_artifacts(extra_artifacts)
        return TrackedRun(
            run_id=run.info.run_id,
            experiment_id=exp_id,
            tracking_uri=uri,
            artifact_uri=run.info.artifact_uri,
        )


def log_xgboost_run(
    model: Any,
    feature_columns: list[str],
    metrics: dict[str, float | int | None],
    horizon: int = 24,
    run_name: str = "xgboost",
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_dir: Path | str | None = None,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
    extra_artifacts: dict[str, Path | str] | None = None,
) -> TrackedRun:
    """
    Logs an XGBoost challenger run + native JSON model artifact to local MLflow.
    """
    exp_id, uri = configure_mlflow(experiment_name=experiment_name, tracking_dir=tracking_dir)

    xgb_params = model.get_params() if hasattr(model, "get_params") else {}
    selected_xgb = {
        f"xgb_{k}": xgb_params[k]
        for k in ("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "random_state")
        if k in xgb_params
    }
    base_params: dict[str, Any] = {
        "model_type": "xgboost",
        "horizon": horizon,
        "n_features": len(feature_columns),
        "feature_columns": feature_columns,
        **selected_xgb,
    }
    if params:
        base_params.update(params)

    base_tags = {"model_family": "xgboost"}
    if tags:
        base_tags.update({k: str(v) for k, v in tags.items()})

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(base_tags)
        mlflow.log_params(_clean_params(base_params))
        cleaned_metrics = _clean_metrics(metrics)
        if cleaned_metrics:
            mlflow.log_metrics(cleaned_metrics)

        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "xgboost_model.json"
            model.save_model(str(model_file))
            mlflow.log_artifact(str(model_file), artifact_path="model")

            meta_file = Path(tmp) / "feature_schema.json"
            meta_file.write_text(
                json.dumps({"horizon": horizon, "feature_columns": list(feature_columns)}, indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(meta_file), artifact_path="model")

        _log_extra_artifacts(extra_artifacts)
        return TrackedRun(
            run_id=run.info.run_id,
            experiment_id=exp_id,
            tracking_uri=uri,
            artifact_uri=run.info.artifact_uri,
        )


def list_tracked_runs(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_dir: Path | str | None = None,
    max_results: int = 50,
) -> list[dict[str, Any]]:
    """Returns summary dicts for runs logged in the specified local experiment."""
    exp_id, _ = configure_mlflow(experiment_name=experiment_name, tracking_dir=tracking_dir)
    client = MlflowClient()
    runs = client.search_runs(
        experiment_ids=[exp_id],
        order_by=["attributes.start_time DESC"],
        max_results=max_results,
    )
    return [
        {
            "run_id": r.info.run_id,
            "run_name": r.info.run_name,
            "status": r.info.status,
            "params": dict(r.data.params),
            "metrics": dict(r.data.metrics),
            "tags": dict(r.data.tags),
            "artifact_uri": r.info.artifact_uri,
        }
        for r in runs
    ]
