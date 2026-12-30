"""
Tests for src/mlops/registry.py (versioned registry, champion loading, and rollback).
Run with: pytest tests/test_mlops_registry.py -v
"""
import hashlib
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.cost_optimizer import DEFAULT_MODEL_PATH
from src.mlops.registry import (
    DEFAULT_REGISTRY_DIR,
    get_active_champion,
    get_version,
    init_registry,
    list_versions,
    load_champion_model,
    load_manifest,
    load_version_artifact,
    register_model_version,
    rollback_champion,
    set_active_champion,
)
from src.models.xgboost_model import forecast_xgboost, train_xgboost


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_init_registry_seeds_v0001_without_modifying_production_model(tmp_path):
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Production SARIMAX model missing.")

    prod_hash_before = _sha256(DEFAULT_MODEL_PATH)
    reg_dir = tmp_path / "registry"

    v1 = init_registry(registry_dir=reg_dir, seed_metrics={"cv_mae": 3.04})
    assert v1.version_id == "v0001"
    assert v1.model_type == "sarimax"
    assert v1.status == "champion"
    assert v1.artifact_sha256 == prod_hash_before
    assert _sha256(DEFAULT_MODEL_PATH) == prod_hash_before

    # Idempotent re-init returns same v0001 without resetting manifest
    v1_again = init_registry(registry_dir=reg_dir)
    assert v1_again.version_id == "v0001"
    assert len(list_versions(reg_dir)) == 1
    assert not list(reg_dir.glob("*.tmp"))


def test_register_and_load_sarimax_and_xgboost_versions(tmp_path):
    reg_dir = tmp_path / "registry"
    init_registry(registry_dir=reg_dir)

    # Register candidate SARIMAX v0002 from dict
    spec_v2 = {
        "order": (1, 1, 2),
        "seasonal_order": (0, 1, 1, 24),
        "params": np.array([1.0, 2.0, 3.0]),
        "exog_columns": ["is_weekend"],
        "converged": True,
    }
    v2 = register_model_version(
        model_type="sarimax",
        artifact_source=spec_v2,
        metrics={"cv_mae": 2.95, "test_mae": 2.55},
        mlflow_run_id="run-sarimax-002",
        status="candidate",
        registry_dir=reg_dir,
    )
    assert v2.version_id == "v0002"
    assert v2.mlflow_run_id == "run-sarimax-002"

    # Register candidate XGBoost v0003
    idx = pd.date_range("2026-08-01", periods=220, freq="h", tz="UTC")
    y = pd.Series(50.0 + 10.0 * np.sin(2 * np.pi * idx.hour / 24.0), index=idx)
    xgb_model = train_xgboost(y, horizon=24, params={"n_estimators": 10, "max_depth": 3, "random_state": 42})

    v3 = register_model_version(
        model_type="xgboost",
        artifact_source=xgb_model,
        metrics={"cv_mae": 2.80, "test_mae": 2.40},
        mlflow_run_id="run-xgb-003",
        status="candidate",
        registry_dir=reg_dir,
    )
    assert v3.version_id == "v0003"
    assert len(list_versions(reg_dir)) == 3

    # Active champion is still v0001
    champ_entry, champ_artifact = load_champion_model(registry_dir=reg_dir)
    assert champ_entry.version_id == "v0001"
    assert isinstance(champ_artifact, dict)

    # Activate v0003 and verify XGBoost champion loads and forecasts cleanly
    set_active_champion("v0003", reason="Test activation", registry_dir=reg_dir)
    new_champ, loaded_xgb = load_champion_model(registry_dir=reg_dir)
    assert new_champ.version_id == "v0003"
    preds = forecast_xgboost(loaded_xgb, y, horizon=24)
    assert len(preds) == 24
    assert get_version("v0001", reg_dir).status == "archived"


def test_rollback_preserves_artifacts_and_audits_history(tmp_path):
    reg_dir = tmp_path / "registry"
    init_registry(registry_dir=reg_dir)

    # Cannot roll back when only v0001 has ever been champion
    with pytest.raises(ValueError, match="No previous champion"):
        rollback_champion(registry_dir=reg_dir)

    spec_v2 = {
        "order": (1, 1, 2),
        "seasonal_order": (0, 1, 1, 24),
        "params": np.array([1.0, 2.0, 3.0]),
        "exog_columns": ["is_weekend"],
        "converged": True,
    }
    v2 = register_model_version("sarimax", spec_v2, metrics={"cv_mae": 2.90}, registry_dir=reg_dir)
    set_active_champion(v2.version_id, reason="Promoted v0002", registry_dir=reg_dir)

    # Roll back automatically to v0001
    restored = rollback_champion(reason="MAE regression in production", registry_dir=reg_dir)
    assert restored.version_id == "v0001"
    assert get_active_champion(reg_dir).version_id == "v0001"
    assert get_version("v0002", reg_dir).status == "rolled_back"

    # Both immutable artifact files remain intact on disk
    assert (reg_dir / get_version("v0001", reg_dir).artifact_rel_path).exists()
    assert (reg_dir / get_version("v0002", reg_dir).artifact_rel_path).exists()

    manifest = load_manifest(reg_dir)
    actions = [h["action"] for h in manifest["history"]]
    assert actions == ["init_seed", "register", "activate", "rollback"]


def test_checksum_mismatch_is_rejected(tmp_path):
    reg_dir = tmp_path / "registry"
    v1 = init_registry(registry_dir=reg_dir)
    artifact = reg_dir / v1.artifact_rel_path
    with open(artifact, "wb") as f:
        pickle.dump({"tampered": True}, f)

    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_version_artifact("v0001", registry_dir=reg_dir, verify_checksum=True)


def test_seeded_project_registry_matches_production_model():
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Production model missing.")
    manifest_path = DEFAULT_REGISTRY_DIR / "registry.json"
    if not manifest_path.exists():
        pytest.skip("Project model_registry not seeded yet.")

    champ = get_active_champion(DEFAULT_REGISTRY_DIR)
    assert champ.version_id == "v0001"
    assert champ.status == "champion"
    assert champ.artifact_sha256 == _sha256(DEFAULT_MODEL_PATH)
