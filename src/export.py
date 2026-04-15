import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src.config import CANONICAL_MODEL_PATH, EXPORTS_DIR, PRIMARY_METRIC


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def export_model(model, export_tag: str, metrics: dict[str, float], description: str) -> dict[str, str]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    version_dir = EXPORTS_DIR / f"{timestamp}-{export_tag}"
    versioned_model_path = version_dir / "emotion_model"
    meta_path = version_dir / "meta.json"

    _reset_dir(CANONICAL_MODEL_PATH)
    _reset_dir(versioned_model_path)
    version_dir.mkdir(parents=True, exist_ok=True)

    model.export(CANONICAL_MODEL_PATH)
    model.export(versioned_model_path)

    meta = {
        "export_tag": export_tag,
        "description": description,
        "primary_metric": PRIMARY_METRIC,
        "metrics": metrics,
        "canonical_model_path": str(CANONICAL_MODEL_PATH),
        "versioned_model_path": str(versioned_model_path),
        "exported_at_utc": timestamp,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "canonical_model_path": str(CANONICAL_MODEL_PATH),
        "versioned_model_path": str(versioned_model_path),
        "meta_path": str(meta_path),
    }
