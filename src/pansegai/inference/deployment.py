"""Load and verify a versioned CT inference deployment."""
from dataclasses import dataclass
import json
from pathlib import Path

from pansegai.inference.model_bundle import sha256_file


@dataclass(frozen=True)
class InferenceDeployment:
    config_path: Path
    metadata: dict
    artifacts: dict[str, Path]
    model_directory: Path


def load_inference_deployment(path: str | Path) -> InferenceDeployment:
    config_path = Path(path).expanduser().resolve()
    root = config_path.parent
    data = json.loads(config_path.read_text())

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported inference configuration schema.")
    if data.get("modality") != "CT":
        raise ValueError("This deployment loader supports CT only.")
    if data.get("target") != "pancreas_parenchyma":
        raise ValueError("Unexpected segmentation target.")
    if data.get("source_label_mapping") != {"0": 0, "1": 1, "2": 0}:
        raise ValueError("Unexpected source-label mapping.")
    if data.get("checkpoint_name") != "checkpoint_final.pth":
        raise ValueError("This deployment requires the final checkpoint.")
    if type(data.get("fold")) is not int or data["fold"] not in (0, 1, 2):
        raise ValueError("Invalid fold.")
    for key in ("model_id", "trainer", "nnunet_version"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Missing {key}.")

    def inside(relative):
        if not isinstance(relative, str) or not relative:
            raise ValueError("Missing artifact path.")
        candidate = Path(relative)
        resolved = (root / candidate).resolve()
        if candidate.is_absolute() or not resolved.is_relative_to(root):
            raise ValueError("Artifact path escapes the model directory.")
        return resolved

    required = {
        "checkpoint", "plans", "dataset", "trainer_source",
        "training_configuration", "splits",
    }
    entries = data.get("artifacts", {})
    if not isinstance(entries, dict) or not required.issubset(entries):
        raise ValueError("Required model artifacts are missing.")

    artifacts = {}
    for name in sorted(required):
        entry = entries[name]
        artifact = inside(entry["path"])
        if not artifact.is_file():
            raise ValueError(f"Missing artifact: {name}")
        if sha256_file(artifact) != entry.get("sha256"):
            raise ValueError(f"Artifact hash mismatch: {name}")
        artifacts[name] = artifact

    model = inside(data.get("model_directory"))
    expected = {
        "checkpoint": model / f"fold_{data['fold']}" / data["checkpoint_name"],
        "plans": model / "plans.json",
        "dataset": model / "dataset.json",
    }
    for name, location in expected.items():
        if artifacts[name] != location.resolve():
            raise ValueError(f"{name} is not the file the predictor would load.")

    return InferenceDeployment(config_path, data, artifacts, model)
