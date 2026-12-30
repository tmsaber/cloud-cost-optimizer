"""
registry.py

Versioned local model registry with immutable artifacts, atomic manifest
updates, champion loading, and safe rollback.

Stores:
  - `registry.json` (atomic temp-file + `os.replace` writes)
  - `versions/v0001_sarimax.pkl`, `versions/v0002_xgboost.json`, ...

Never deletes historical version artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.cost_optimizer import DEFAULT_MODEL_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_DIR = REPO_ROOT / "model_registry"

VALID_MODEL_TYPES = ("sarimax", "xgboost")
VALID_STATUSES = ("champion", "candidate", "archived", "rejected", "rolled_back")


@dataclass
class RegisteredModelVersion:
    version_id: str
    model_type: str
    artifact_rel_path: str
    artifact_sha256: str
    status: str
    created_at: str
    metrics: dict[str, float] = field(default_factory=dict)
    mlflow_run_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RegisteredModelVersion:
        return cls(
            version_id=str(payload["version_id"]),
            model_type=str(payload["model_type"]),
            artifact_rel_path=str(payload["artifact_rel_path"]),
            artifact_sha256=str(payload["artifact_sha256"]),
            status=str(payload["status"]),
            created_at=str(payload["created_at"]),
            metrics={k: float(v) for k, v in payload.get("metrics", {}).items()},
            mlflow_run_id=payload.get("mlflow_run_id"),
            metadata=dict(payload.get("metadata", {})),
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".registry_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _manifest_path(registry_dir: Path | str | None = None) -> Path:
    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    return base / "registry.json"


def _versions_dir(registry_dir: Path | str | None = None) -> Path:
    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    return base / "versions"


def load_manifest(registry_dir: Path | str | None = None) -> dict[str, Any]:
    mpath = _manifest_path(registry_dir)
    if not mpath.exists():
        raise FileNotFoundError(
            f"Model registry manifest not found at {mpath}. Call init_registry() first."
        )
    return json.loads(mpath.read_text(encoding="utf-8"))


def _next_version_id(manifest: dict[str, Any]) -> str:
    existing = manifest.get("versions", {})
    max_num = 0
    for vid in existing:
        if vid.startswith("v") and vid[1:].isdigit():
            max_num = max(max_num, int(vid[1:]))
    return f"v{max_num + 1:04d}"


def init_registry(
    registry_dir: Path | str | None = None,
    seed_model_path: Path | str | None = None,
    seed_metrics: dict[str, float] | None = None,
    mlflow_run_id: str | None = None,
) -> RegisteredModelVersion:
    """
    Initializes the local model registry and seeds `v0001` as the initial
    `champion` from `models/production/sarimax_cpu_model.pkl` (read-only copy).
    Idempotent: if already initialized, returns the current `v0001` entry.
    """
    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    mpath = _manifest_path(base)
    vdir = _versions_dir(base)
    vdir.mkdir(parents=True, exist_ok=True)

    if mpath.exists():
        manifest = load_manifest(base)
        if "v0001" in manifest.get("versions", {}):
            return RegisteredModelVersion.from_dict(manifest["versions"]["v0001"])

    src_model = Path(seed_model_path) if seed_model_path is not None else DEFAULT_MODEL_PATH
    if not src_model.exists():
        raise FileNotFoundError(f"Cannot seed registry: model file not found at {src_model}")

    with open(src_model, "rb") as f:
        spec = pickle.load(f)

    dest_artifact = vdir / "v0001_sarimax.pkl"
    if dest_artifact.exists():
        raise FileExistsError(f"Refusing to overwrite immutable artifact {dest_artifact}")
    shutil.copy2(src_model, dest_artifact)

    now_iso = datetime.now(timezone.utc).isoformat()
    entry = RegisteredModelVersion(
        version_id="v0001",
        model_type="sarimax",
        artifact_rel_path=str(dest_artifact.relative_to(base).as_posix()),
        artifact_sha256=_sha256_file(dest_artifact),
        status="champion",
        created_at=now_iso,
        metrics={k: float(v) for k, v in (seed_metrics or {}).items()},
        mlflow_run_id=mlflow_run_id,
        metadata={
            "order": list(spec["order"]) if spec.get("order") is not None else None,
            "seasonal_order": list(spec["seasonal_order"]) if spec.get("seasonal_order") is not None else None,
            "exog_columns": list(spec.get("exog_columns", [])),
            "converged": bool(spec.get("converged", True)),
            "seeded_from": str(src_model),
        },
    )

    manifest = {
        "schema_version": 1,
        "active_champion_version": "v0001",
        "versions": {"v0001": entry.to_dict()},
        "history": [
            {
                "timestamp": now_iso,
                "action": "init_seed",
                "version_id": "v0001",
                "previous_champion": None,
                "reason": "Seeded initial SARIMAX champion from production model.",
            }
        ],
    }
    _atomic_write_json(mpath, manifest)
    return entry


def register_model_version(
    model_type: str,
    artifact_source: Path | str | dict[str, Any] | Any,
    metrics: dict[str, float] | None = None,
    mlflow_run_id: str | None = None,
    status: str = "candidate",
    metadata: dict[str, Any] | None = None,
    registry_dir: Path | str | None = None,
) -> RegisteredModelVersion:
    """
    Registers a new immutable model version in the registry without modifying
    the active champion.
    - For `sarimax`: `artifact_source` may be a spec dict or path to `.pkl`.
    - For `xgboost`: `artifact_source` may be a fitted `XGBRegressor` or path to `.json`.
    """
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(f"model_type must be one of {VALID_MODEL_TYPES}, got {model_type!r}")
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}, got {status!r}")

    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    manifest = load_manifest(base)
    vdir = _versions_dir(base)
    vdir.mkdir(parents=True, exist_ok=True)

    version_id = _next_version_id(manifest)
    ext = ".pkl" if model_type == "sarimax" else ".json"
    dest_artifact = vdir / f"{version_id}_{model_type}{ext}"
    if dest_artifact.exists():
        raise FileExistsError(f"Refusing to overwrite existing immutable artifact {dest_artifact}")

    if isinstance(artifact_source, (str, Path)):
        src_path = Path(artifact_source)
        if not src_path.exists():
            raise FileNotFoundError(f"Source artifact not found: {src_path}")
        shutil.copy2(src_path, dest_artifact)
    elif model_type == "sarimax" and isinstance(artifact_source, dict):
        with open(dest_artifact, "wb") as f:
            pickle.dump(artifact_source, f)
    elif model_type == "xgboost" and hasattr(artifact_source, "save_model"):
        artifact_source.save_model(str(dest_artifact))
    else:
        raise TypeError(f"Unsupported artifact_source {type(artifact_source).__name__} for {model_type!r}")

    now_iso = datetime.now(timezone.utc).isoformat()
    entry = RegisteredModelVersion(
        version_id=version_id,
        model_type=model_type,
        artifact_rel_path=str(dest_artifact.relative_to(base).as_posix()),
        artifact_sha256=_sha256_file(dest_artifact),
        status=status,
        created_at=now_iso,
        metrics={k: float(v) for k, v in (metrics or {}).items()},
        mlflow_run_id=mlflow_run_id,
        metadata=dict(metadata or {}),
    )

    manifest["versions"][version_id] = entry.to_dict()
    manifest["history"].append(
        {
            "timestamp": now_iso,
            "action": "register",
            "version_id": version_id,
            "previous_champion": manifest.get("active_champion_version"),
            "reason": f"Registered {model_type} version with status={status}.",
        }
    )
    _atomic_write_json(_manifest_path(base), manifest)
    return entry


def get_version(version_id: str, registry_dir: Path | str | None = None) -> RegisteredModelVersion:
    manifest = load_manifest(registry_dir)
    if version_id not in manifest.get("versions", {}):
        raise KeyError(f"Version {version_id!r} not found in registry.")
    return RegisteredModelVersion.from_dict(manifest["versions"][version_id])


def get_active_champion(registry_dir: Path | str | None = None) -> RegisteredModelVersion:
    manifest = load_manifest(registry_dir)
    vid = manifest.get("active_champion_version")
    if not vid or vid not in manifest.get("versions", {}):
        raise KeyError("No active champion version recorded in registry manifest.")
    return RegisteredModelVersion.from_dict(manifest["versions"][vid])


def list_versions(registry_dir: Path | str | None = None) -> list[RegisteredModelVersion]:
    manifest = load_manifest(registry_dir)
    return [
        RegisteredModelVersion.from_dict(manifest["versions"][vid])
        for vid in sorted(manifest["versions"].keys())
    ]


def load_version_artifact(
    version_id: str,
    registry_dir: Path | str | None = None,
    verify_checksum: bool = True,
) -> tuple[RegisteredModelVersion, Any]:
    """Loads and integrity-verifies a registered version's model artifact."""
    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    entry = get_version(version_id, registry_dir=base)
    artifact_path = base / entry.artifact_rel_path
    if not artifact_path.exists():
        raise FileNotFoundError(f"Immutable artifact missing: {artifact_path}")

    if verify_checksum:
        actual_hash = _sha256_file(artifact_path)
        if actual_hash != entry.artifact_sha256:
            raise ValueError(
                f"Checksum mismatch for {version_id}: expected {entry.artifact_sha256}, got {actual_hash}"
            )

    if entry.model_type == "sarimax":
        with open(artifact_path, "rb") as f:
            return entry, pickle.load(f)
    if entry.model_type == "xgboost":
        import xgboost as xgb

        model = xgb.XGBRegressor()
        model.load_model(str(artifact_path))
        return entry, model
    raise ValueError(f"Unsupported model_type {entry.model_type!r}")


def load_champion_model(
    registry_dir: Path | str | None = None,
    verify_checksum: bool = True,
) -> tuple[RegisteredModelVersion, Any]:
    """Loads the active champion entry and its deserialized model artifact."""
    champion = get_active_champion(registry_dir=registry_dir)
    return load_version_artifact(
        champion.version_id,
        registry_dir=registry_dir,
        verify_checksum=verify_checksum,
    )


def set_active_champion(
    version_id: str,
    reason: str = "Manual activation",
    registry_dir: Path | str | None = None,
    previous_status: str = "archived",
    action: str = "activate",
) -> RegisteredModelVersion:
    """
    Atomically switches `active_champion_version` to `version_id` while
    preserving all previous artifacts and recording an audit trail entry.
    """
    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    manifest = load_manifest(base)
    if version_id not in manifest["versions"]:
        raise KeyError(f"Version {version_id!r} not found in registry.")

    # Verify artifact exists & passes SHA-256 before switching champion
    load_version_artifact(version_id, registry_dir=base, verify_checksum=True)

    prev_vid = manifest.get("active_champion_version")
    now_iso = datetime.now(timezone.utc).isoformat()

    if prev_vid and prev_vid != version_id and prev_vid in manifest["versions"]:
        manifest["versions"][prev_vid]["status"] = previous_status

    manifest["versions"][version_id]["status"] = "champion"
    manifest["active_champion_version"] = version_id
    manifest["history"].append(
        {
            "timestamp": now_iso,
            "action": action,
            "version_id": version_id,
            "previous_champion": prev_vid,
            "reason": reason,
        }
    )
    _atomic_write_json(_manifest_path(base), manifest)
    return RegisteredModelVersion.from_dict(manifest["versions"][version_id])


def rollback_champion(
    target_version: str | None = None,
    reason: str = "Rollback to prior stable champion",
    registry_dir: Path | str | None = None,
) -> RegisteredModelVersion:
    """
    Safely rolls back `active_champion_version` to `target_version` (or to the
    most recent prior champion from the audit history), marking the demoted
    champion as `rolled_back` without deleting any artifacts.
    """
    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    manifest = load_manifest(base)
    current_vid = manifest.get("active_champion_version")

    resolved_target = target_version
    if resolved_target is None:
        for event in reversed(manifest.get("history", [])):
            prev = event.get("previous_champion")
            if prev and prev != current_vid and prev in manifest["versions"]:
                resolved_target = prev
                break

    if not resolved_target:
        raise ValueError("No previous champion version available to roll back to.")
    if resolved_target == current_vid:
        raise ValueError(f"Target version {resolved_target!r} is already the active champion.")

    return set_active_champion(
        version_id=resolved_target,
        reason=reason,
        registry_dir=base,
        previous_status="rolled_back",
        action="rollback",
    )


def record_version_decision(
    version_id: str,
    status: str,
    reason: str,
    metadata_updates: dict[str, Any] | None = None,
    registry_dir: Path | str | None = None,
) -> RegisteredModelVersion:
    """Updates a candidate version's status (e.g. `rejected`) and records an audit event."""
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}, got {status!r}")

    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    manifest = load_manifest(base)
    if version_id not in manifest.get("versions", {}):
        raise KeyError(f"Version {version_id!r} not found in registry.")

    manifest["versions"][version_id]["status"] = status
    if metadata_updates:
        manifest["versions"][version_id].setdefault("metadata", {}).update(metadata_updates)

    manifest["history"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": f"mark_{status}",
            "version_id": version_id,
            "previous_champion": manifest.get("active_champion_version"),
            "reason": reason,
        }
    )
    _atomic_write_json(_manifest_path(base), manifest)
    return RegisteredModelVersion.from_dict(manifest["versions"][version_id])


def record_lifecycle_event(
    action: str,
    reason: str,
    version_id: str | None = None,
    registry_dir: Path | str | None = None,
) -> None:
    """Appends an audit event (e.g. `retrain_failed`) without changing active champion."""
    base = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    manifest = load_manifest(base)
    manifest["history"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "version_id": version_id,
            "previous_champion": manifest.get("active_champion_version"),
            "reason": reason,
        }
    )
    _atomic_write_json(_manifest_path(base), manifest)
