"""File-based model registry (model versioning).

Layout::

    models/
      registry.json                 <- which version is "production" + history
      v20261113-141500/
        model.joblib                <- fitted pipeline + decision threshold
        metadata.json               <- metrics, config, dataset hash, checksum

Why this answers the reviewer's questions:

* *Which model produced a prediction?* Every prediction carries
  ``model_version``; the matching folder holds the exact artifact and the
  metrics/config/dataset it came from.
* *How do we roll back?* ``promote_version("<older version>")`` repoints
  production; nothing is overwritten or deleted.

This is deliberately simple and dependency-free. MLflow's Model Registry
provides the same ideas with a UI and remote storage and is the natural
next step (see README "Next steps").

Security: ``joblib.load`` unpickles Python objects and can execute arbitrary
code. Only load artifacts produced by this project's own training run. The
SHA-256 recorded in ``metadata.json`` is verified on load to detect
accidental corruption or a swapped file; it is not a substitute for
controlling who can write to ``models/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from src.exceptions import ModelIntegrityError, ModelNotFoundError

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
REGISTRY_FILE = "registry.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "sklearn", "xgboost", "joblib"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = "not installed"
    return versions


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
            cwd=Path(__file__).resolve().parents[2],
        )
        return result.stdout.strip() or None if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _read_registry(models_dir: Path) -> dict[str, Any]:
    path = models_dir / REGISTRY_FILE
    if not path.is_file():
        return {"production": None, "versions": {}}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_registry(models_dir: Path, registry: dict[str, Any]) -> None:
    path = models_dir / REGISTRY_FILE
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(registry, handle, indent=2)
    tmp.replace(path)


def new_version_id(models_dir: Path) -> str:
    """Timestamp-based id, e.g. ``v20261113-141500`` (UTC). Never reused."""
    base = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")
    version, suffix = base, 1
    while (models_dir / version).exists():
        suffix += 1
        version = f"{base}-{suffix}"
    return version


def save_model_version(
    pipeline,
    threshold: float,
    metadata: dict[str, Any],
    models_dir: str | Path,
    *,
    promote: bool = True,
) -> tuple[str, Path, dict[str, Any]]:
    """Persist a trained pipeline as a new, immutable version.

    Returns:
        (version, version_directory, full_metadata)
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    version = new_version_id(models_dir)
    version_dir = models_dir / version
    version_dir.mkdir()

    model_path = version_dir / MODEL_FILE
    joblib.dump(
        {"pipeline": pipeline, "threshold": float(threshold), "version": version},
        model_path,
    )

    full_metadata = {
        "model_version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact_sha256": _sha256(model_path),
        "library_versions": _library_versions(),
        "git_commit": _git_commit(),
        **metadata,
    }
    with (version_dir / METADATA_FILE).open("w", encoding="utf-8") as handle:
        json.dump(full_metadata, handle, indent=2, default=str)

    registry = _read_registry(models_dir)
    registry["versions"][version] = {
        "created_at": full_metadata["created_at"],
        "test_auprc": full_metadata.get("metrics", {}).get("test", {}).get("auprc"),
    }
    if promote or registry["production"] is None:
        registry["production"] = version
    _write_registry(models_dir, registry)

    logger.info("Saved model version %s to %s (production=%s)",
                version, version_dir, registry["production"])
    return version, version_dir, full_metadata


def list_versions(models_dir: str | Path) -> dict[str, Any]:
    """Registry contents: ``{"production": ..., "versions": {...}}``."""
    return _read_registry(Path(models_dir))


def production_version(models_dir: str | Path) -> str:
    """Version id currently marked as production.

    Raises:
        ModelNotFoundError: no model has been trained yet.
    """
    version = _read_registry(Path(models_dir)).get("production")
    if not version:
        raise ModelNotFoundError(
            f"No production model registered in {models_dir}. "
            "Train one first: python scripts/train.py"
        )
    return version


def promote_version(models_dir: str | Path, version: str) -> None:
    """Make ``version`` the production model (also used for rollback)."""
    models_dir = Path(models_dir)
    registry = _read_registry(models_dir)
    if version not in registry["versions"] or not (models_dir / version / MODEL_FILE).is_file():
        raise ModelNotFoundError(f"Model version not found: {version}")
    previous = registry["production"]
    registry["production"] = version
    _write_registry(models_dir, registry)
    logger.info("Production model changed: %s -> %s", previous, version)


def load_model_version(
    models_dir: str | Path,
    version: str | None = None,
    *,
    verify_checksum: bool = True,
) -> tuple[Any, float, dict[str, Any]]:
    """Load a registered version (default: production).

    Returns:
        (pipeline, threshold, metadata)

    Raises:
        ModelNotFoundError: the version or its files do not exist.
        ModelIntegrityError: the artifact does not match its recorded checksum.
    """
    models_dir = Path(models_dir)
    version = version or production_version(models_dir)
    version_dir = models_dir / version
    model_path = version_dir / MODEL_FILE
    metadata_path = version_dir / METADATA_FILE

    if not model_path.is_file() or not metadata_path.is_file():
        raise ModelNotFoundError(f"Model files not found for version {version} in {version_dir}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    if verify_checksum:
        actual = _sha256(model_path)
        if actual != metadata.get("artifact_sha256"):
            raise ModelIntegrityError(
                f"Checksum mismatch for model {version}: the artifact on disk is not "
                "the one that was registered. Refusing to load it."
            )

    artifact = joblib.load(model_path)
    logger.info("Loaded model version %s", version)
    return artifact["pipeline"], float(artifact["threshold"]), metadata
