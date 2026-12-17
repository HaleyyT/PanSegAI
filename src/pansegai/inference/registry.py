"""Shared model identities and deployment capabilities; no implicit fallback."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.util import find_spec
from importlib.metadata import version, PackageNotFoundError


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    modality: str
    backend: str
    devices: tuple[str, ...]
    stage: str
    target: str = "whole pancreas"


MODELS = tuple(
    Model(model_id, name, modality, backend, devices, stage)
    for modality in ("CT", "MRI_T2")
    for model_id, name, backend, devices, stage in (
        ("pansegai", "PanSegAI", "nnunetv2", ("cpu", "cuda", "mps"), "experimental"),
        ("nnunet", "nnU-Net", "nnunetv2", ("cpu", "cuda", "mps"), "baseline"),
        ("totalsegmentator", "TotalSegmentator", "totalsegmentator", ("cpu", "cuda"), "pretrained"),
    )
)


def get_model(model_id: str, modality: str) -> Model:
    for model in MODELS:
        if model.id == model_id and model.modality == modality:
            return model
    raise ValueError(f"Unknown model/modality selection: {model_id} / {modality}.")


def total_adapter_ready() -> bool:
    if find_spec('totalsegmentator') is None or find_spec('torch') is None:
        return False
    try:
        return version('TotalSegmentator') == '2.18.0'
    except PackageNotFoundError:
        return False


def model_catalog(*, modality: str, interface: str, nnunet_ready: bool = False,
                  nnunet_error: str | None = None, contract: dict | None = None) -> list[dict]:
    """Report adapter readiness separately from runtime hardware availability.

    A CLI TotalSegmentator adapter can be installed without cached weights;
    its normal upstream weight acquisition still happens only during inference.
    MRI and experimental models require explicit reviewed deployment bindings.
    """
    if interface not in {"web", "cli"}:
        raise ValueError("Interface must be web or cli.")
    get_model("nnunet", modality)  # Reject unsupported modality, including guessed MRI sequences.
    records = []
    for model in (m for m in MODELS if m.modality == modality):
        available = False
        if model.id == "pansegai":
            reason = "Experimental candidate; evaluation and deployment approval pending."
        elif modality == "MRI_T2":
            reason = "MRI T2 release deployment is pending; use an explicitly verified development-review binding."
        elif model.id == "nnunet":
            available = nnunet_ready
            reason = "Verified CT fold-2 checkpoint configured." if available else (nnunet_error or "Configure a verified CT fold-2 model bundle.")
        else:
            available = find_spec("totalsegmentator") is not None and find_spec("torch") is not None
            if available:
                try:
                    available = version("TotalSegmentator") == "2.18.0"
                except PackageNotFoundError:
                    available = False
            reason = "Pretrained CT adapter installed; weights may download on first run. Training overlap is unknown." if available else "Install TotalSegmentator 2.18.0 and PyTorch for this adapter."
        record = {**asdict(model), "available": available, "reason": reason}
        if model.id == "nnunet" and modality == "CT" and available:
            record["binding"] = {k: (contract or {}).get(k) for k in
                                 ("fold", "trainer", "planned_training_epochs", "checkpoint_final_sha256", "target_mapping_version")}
        records.append(record)
    return records


def require_web_selection(model_id: str, modality: str) -> Model:
    """Validate the actual deployed adapter; never execute CT for an MRI request."""
    model = get_model(model_id, modality)
    if modality != "CT" or model_id == "pansegai" or (model_id == "totalsegmentator" and not next(r["available"] for r in model_catalog(modality=modality, interface="web") if r["id"] == model_id)):
        reason = next(r["reason"] for r in model_catalog(modality=modality, interface="web") if r["id"] == model_id)
        raise ValueError(reason)
    return model
